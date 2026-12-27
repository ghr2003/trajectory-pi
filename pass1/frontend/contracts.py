"""Single Source of Truth (SSOT) for Pass-1 frontend HINTS, entity, and support contracts."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re

from .finger_review import validate_finger_review
from .source_identity import source_id
from .working_parts import source_expectations

SCHEMA = "video_only_frontend_manifest_v1"
RESTING_POSES = ("flat_broad_face", "upright_base", "unknown")
VISIBLE_EXTENTS = ("complete", "partial", "unknown")
ENTITY_KINDS = ("free", "static")
INITIAL_SUPPORT_MODES = ("environment", "hand_held", "airborne", "static")
COLLISION_REPRESENTATIONS = ("mesh", "support_plane")
HAND_SIDES = ("left", "right")
PHASE_MODES = ("acquire", "maintain", "release", "free")
HAND_REGIONS = ("thumb", "index", "middle", "ring", "little", "palm")
REGISTRATION_OBJECT_KEYS = ("id", "resting_pose", "static")


def read(path):
    return json.loads(Path(path).read_text())


def frontend_deployment(data):
    frontend = {
        key: value
        for key, value in data.items()
        if key
        not in {
            "pipeline_steps",
            "final_report",
            "backend",
            "authoring",
            "trajectory_mode",
            "supervision",
            "repair",
            "hypothesis_repair_release",
        }
    }
    if "backend" in data:
        scene = data["backend"]["scene_adapter"]
        frontend["retarget_scene"] = {
            key: scene[key] for key in ("physics", "robots_by_hand", "robot_embodiment")
        }
    return frontend


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def mesh_anchor(hints, segmentation_prompt):
    return hints.get("registration", {}).get("mesh_anchors", {}).get(segmentation_prompt["role"], segmentation_prompt)


def _raise_errors(errors):
    if not errors:
        return
    if len(errors) == 1:
        raise ValueError(errors[0])
    raise ValueError(f"Hints validation failed with {len(errors)} errors:\n" + "\n".join(f"- {msg}" for msg in errors))


def _record_error(errors, message):
    if errors is None:
        raise ValueError(message)
    errors.append(message)


def require_keys(value, allowed, name, *, errors=None):
    if not isinstance(value, dict):
        _record_error(
            errors, f"{name}: must be an object/dict (got {type(value).__name__}); allowed fields: {sorted(allowed)}"
        )
        return False
    extra = set(value) - set(allowed)
    if extra:
        _record_error(errors, f"{name}: unsupported fields {sorted(extra)} (allowed: {sorted(allowed)})")
        return False
    return True


def validate_receptacle_target(value, *, errors=None):
    fields = {"hint_role", "preserve_initial_pose", "rationale"}
    if not isinstance(value, dict) or set(value) != fields:
        _record_error(
            errors, "receptacle_target: requires exact fields ['hint_role', 'preserve_initial_pose', 'rationale']"
        )
        return False
    ok = True
    for k in ("hint_role", "rationale"):
        if not (isinstance(value[k], str) and value[k].strip()):
            _record_error(errors, f"receptacle_target.{k}: must be a nonempty string")
            ok = False
    if type(value["preserve_initial_pose"]) is not bool:
        _record_error(errors, "receptacle_target.preserve_initial_pose: must be a boolean")
        ok = False
    return ok


def bank_object(hints, *, errors=None):
    interaction = hints.get("interaction") if isinstance(hints.get("interaction"), dict) else {}
    raw_entities = hints.get("scene_entities")
    entities = raw_entities if isinstance(raw_entities, dict) else {}
    objects = [name for name, spec in entities.items() if isinstance(spec, dict) and spec.get("role") == "manipulated"]
    if len(objects) > 1:
        if "primary_object" not in interaction or any(
            not isinstance(entities[name], dict) or entities[name].get("kind") != "free" for name in objects
        ):
            _record_error(
                errors,
                "interaction.primary_object: multiple manipulated entities need free bodies (kind='free') and an explicit primary_object",
            )
    if "primary_object" in interaction:
        name = interaction["primary_object"]
        if (
            not isinstance(name, str)
            or name not in objects
            or not isinstance(entities.get(name), dict)
            or entities[name].get("kind") != "free"
        ):
            found = entities.get(name) if isinstance(name, str) else None
            detail = (
                f" (entity {name!r} has kind={found.get('kind')!r}, role={found.get('role')!r})"
                if isinstance(found, dict)
                else f" (got {name!r}; free manipulated entities: {sorted(objects)})"
            )
            _record_error(
                errors,
                "interaction.primary_object: must name a free manipulated scene entity (kind='free', role='manipulated')"
                + detail,
            )
            return None
        return name
    if "scene_entities" not in hints:
        return "object"
    return objects[0] if len(objects) == 1 else None


def contact_target(hints, *, errors=None):
    """Select the existing scalar contact domain, preserving all scene bodies."""
    raw_entities = hints.get("scene_entities")
    entities = raw_entities if isinstance(raw_entities, dict) else {}
    targets = [
        name
        for name, spec in entities.items()
        if isinstance(spec, dict) and spec.get("role") in ("receptacle", "work_surface")
    ]
    interaction = hints.get("interaction") if isinstance(hints.get("interaction"), dict) else {}
    selected = interaction.get("primary_target")
    if selected is not None:
        if not isinstance(selected, str) or selected not in targets:
            found = entities.get(selected) if isinstance(selected, str) else None
            detail = (
                f" (entity {selected!r} has role={found.get('role')!r})"
                if isinstance(found, dict)
                else f" (got {selected!r}; declared targets: {sorted(targets)})"
            )
            _record_error(
                errors,
                "interaction.primary_target: must name a declared entity with role in ('receptacle', 'work_surface')"
                + detail,
            )
            return None
        return selected
    if len(targets) > 1:
        _record_error(
            errors,
            f"interaction.primary_target: multiple contact environment entities {sorted(targets)} require interaction.primary_target; all other entities remain in the scene",
        )
        return None
    return targets[0] if targets else None


def reference_banks(hints):
    """Index relative-pose references by hand and object, keeping legacy primary paths."""
    sides = participating_hands(hints)
    primary = bank_object(hints)
    other = sorted(
        name
        for name, spec in hints.get("scene_entities", {}).items()
        if spec.get("kind") == "free" and spec.get("role") in ("manipulated", "workpiece") and name != primary
    )
    objects = ([primary] if primary is not None else []) + other
    for side in sides:
        for name in objects:
            if name == primary:
                suffix = "" if side == sides[0] else "_" + side
            else:
                suffix = "_" + side + "__" + name
            yield side, name, suffix


def validate_scene_entities(entities, labels, *, errors=None):
    local = [] if errors is None else errors
    if not isinstance(entities, dict) or not entities:
        local.append(
            "scene_entities: must be a nonempty object/dict mapping entity_id -> spec "
            f"(got {type(entities).__name__}); Pass-1 frontend needs at least one rigid entity"
        )
        if errors is None:
            _raise_errors(local)
        return
    if labels is not None and set(entities) != set(labels):
        missing = sorted(set(labels) - set(entities))
        extra = sorted(set(entities) - set(labels))
        local.append(
            f"scene_entities: IDs must match the declared object anchors (missing={missing}, extra={extra})"
        )
    for name, spec in entities.items():
        path = f"scene_entities.{name}"
        if (
            not isinstance(name, str)
            or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name)
            or name == "robot"
            or name.startswith("hand_")
        ):
            local.append(f"{path}: Unsafe or reserved scene entity ID: {name!r}")
        if not isinstance(spec, dict):
            local.append(f"{path}: scene entity declaration must be an object/dict (got {type(spec).__name__})")
            continue
        require_keys(spec, {"role", "kind", "initial_support", "mass_kg", "collision_representation"}, path, errors=local)
        if "role" in spec and not (isinstance(spec["role"], str) and spec["role"].strip()):
            local.append(f"{path}.role: must be a nonempty string or omitted")
        if "kind" in spec and spec["kind"] not in ENTITY_KINDS:
            local.append(f'{path}.kind: got {spec["kind"]!r}; allowed: {ENTITY_KINDS}')
        if "mass_kg" in spec:
            mass = spec["mass_kg"]
            if type(mass) not in (int, float) or not math.isfinite(mass) or mass <= 0:
                local.append(f"{path}.mass_kg: must be a positive finite number")
        if "collision_representation" in spec:
            representation = spec["collision_representation"]
            if representation not in COLLISION_REPRESENTATIONS:
                local.append(
                    f"{path}.collision_representation: got {representation!r}; allowed: {COLLISION_REPRESENTATIONS}"
                )
            elif representation == "support_plane" and (spec.get("kind"), spec.get("role")) != (
                "static",
                "work_surface",
            ):
                local.append(
                    f"{path}.collision_representation: 'support_plane' requires kind='static' and role='work_surface' "
                    f"(got kind={spec.get('kind')!r}, role={spec.get('role')!r})"
                )
        if "initial_support" in spec:
            initial_support(name, spec, entities, errors=local)
    if errors is None:
        _raise_errors(local)


def initial_support(name, spec, entities, *, errors=None):
    """Validate a support declaration and bind its logical IDs to native bodies."""
    local = [] if errors is None else errors
    path = f"scene_entities.{name}.initial_support"
    support = spec["initial_support"]
    if not isinstance(support, dict) or set(support) not in (
        {"mode", "support_entities"},
        {"mode", "support_body_names"},
    ):
        local.append(
            f"{path}: must be an object with exact keys ['mode', 'support_entities'] (got {type(support).__name__}"
            + (f" keys={sorted(support)}" if isinstance(support, dict) else "")
            + ")"
        )
        if errors is None:
            _raise_errors(local)
        return None
    mode = support["mode"]
    mode_valid = mode in INITIAL_SUPPORT_MODES
    if not mode_valid:
        local.append(f"{path}.mode: invalid initial_support mode {mode!r}; allowed: {INITIAL_SUPPORT_MODES}")
    elif spec.get("kind") in ENTITY_KINDS and spec.get("kind") != ("static" if mode == "static" else "free"):
        expected_modes = "('static',)" if spec.get("kind") == "static" else "('environment', 'hand_held', 'airborne')"
        local.append(
            f"{path}.mode: mode={mode!r} conflicts with entity kind={spec.get('kind')!r}; expected {expected_modes}"
        )
    elif spec.get("kind") not in ENTITY_KINDS and spec.get("kind") != ("static" if mode == "static" else "free"):
        local.append(f'{path}.mode: initial_support mode {mode!r} conflicts with entity kind {spec.get("kind")!r}')
    legacy = "support_body_names" in support
    list_key = "support_body_names" if legacy else "support_entities"
    targets = support[list_key]
    bodies = []
    if (
        not isinstance(targets, list)
        or not all(isinstance(value, str) and value for value in targets)
        or len(set(targets)) != len(targets)
        or (mode_valid and bool(targets) != (mode == "environment"))
    ):
        local.append(
            f"{path}.{list_key}: mode='environment' requires a distinct nonempty list of statically grounded support entity IDs; other modes require []"
        )
    else:
        from .support_graph import validate_initial_support_targets_dag

        bodies, dag_errs = validate_initial_support_targets_dag(
            name=name,
            entities=entities,
            targets=targets,
            legacy=legacy,
        )
        for derr in dag_errs:
            if derr.startswith("["):
                local.append(f"{path}.{list_key}{derr}")
            else:
                local.append(f"{path}.{list_key}: {derr}")
    if errors is None:
        _raise_errors(local)
    return dict(mode=mode, support_body_names=bodies)


def participating_hands(hints, *, errors=None):
    interaction = hints.get("interaction")
    if not isinstance(interaction, dict):
        _record_error(errors, f"interaction: must be an object/dict (got {type(interaction).__name__})")
        return []
    sides = interaction.get("hands", [interaction.get("hand")])
    if (
        not isinstance(sides, list)
        or len(sides) not in (1, 2)
        or any(side not in HAND_SIDES for side in sides)
        or len(set(sides)) != len(sides)
    ):
        _record_error(
            errors, f"interaction.hands: must be a list of 1 or 2 distinct sides from {HAND_SIDES} (got {sides!r})"
        )
        return []
    anchor = interaction.get("hand", sides[0])
    if anchor not in sides:
        _record_error(
            errors, f"interaction.hand: registration hand {anchor!r} must be one of interaction.hands {sides!r}"
        )
        return []
    return [anchor, *[side for side in sides if side != anchor]]


def phases_by_hand(hints, *, errors=None):
    """Source observations use an explicit side. Legacy phases describe only the registration hand."""
    local = [] if errors is None else errors
    interaction = hints.get("interaction")
    if not isinstance(interaction, dict):
        return {}
    sides = participating_hands(hints, errors=local)
    if not sides:
        return {}
    scoped = interaction.get("phases_by_hand", {})
    if not isinstance(scoped, dict) or not set(scoped) <= set(sides):
        local.append(f"interaction.phases_by_hand: must map participating hands {sides} to phase lists")
        if errors is None:
            _raise_errors(local)
        return {}
    phases = dict(scoped)
    legacy = interaction.get("phases", [])
    if not isinstance(legacy, list) or not all(isinstance(rows, list) for rows in phases.values()):
        local.append("interaction.phases / interaction.phases_by_hand: expected lists of source interaction phases")
        if errors is None:
            _raise_errors(local)
        return {}
    if legacy:
        if sides[0] in phases and phases[sides[0]] != legacy:
            local.append("interaction.phases: legacy phases and named registration-hand phases disagree")
        else:
            phases[sides[0]] = legacy
    if errors is None:
        _raise_errors(local)
    return phases


def _validate_hints_contract(hints, video=None):
    """Validate Pass-1 HINTS envelope in a single aggregated pass, reporting all field errors."""
    errors = []
    if not isinstance(hints, dict):
        _raise_errors([f"hints: must be an object/dict (got {type(hints).__name__})"])
    require_keys(
        hints,
        {
            "schema",
            "reconstruction",
            "interaction",
            "registration",
            "receptacle_target",
            "scene_entities",
            "expected_working_parts",
        },
        "hints",
        errors=errors,
    )
    if hints.get("schema") != "video_only_agent_hints_v1":
        errors.append(f"hints.schema: got {hints.get('schema')!r}; expected 'video_only_agent_hints_v1'")

    reconstruction = hints.get("reconstruction")
    frame_count = None
    image_wh = None
    requests = []
    roles = []
    if not isinstance(reconstruction, dict):
        errors.append(f"reconstruction: required object/dict (got {type(reconstruction).__name__})")
    else:
        require_keys(
            reconstruction, {"schema", "source", "review", "hands", "objects", "relations"}, "reconstruction", errors=errors
        )
        if reconstruction.get("schema") != "rgb_reconstruction_hints_v1":
            errors.append(
                f"reconstruction.schema: got {reconstruction.get('schema')!r}; expected 'rgb_reconstruction_hints_v1'"
            )
        source = reconstruction.get("source")
        if not isinstance(source, dict):
            errors.append(f"reconstruction.source: required object/dict (got {type(source).__name__})")
        else:
            require_keys(
                source, {"video_sha256", "frame_count", "image_size_wh", "fps", "source_id"}, "reconstruction.source", errors=errors
            )
            if video is not None and source.get("video_sha256") != sha(video):
                errors.append("reconstruction.source.video_sha256: hints/video SHA mismatch")
            fc = source.get("frame_count")
            if type(fc) is int and fc > 0:
                frame_count = fc
            else:
                errors.append(f"reconstruction.source.frame_count: must be a positive int (got {fc!r})")
            wh = source.get("image_size_wh")
            if isinstance(wh, list) and len(wh) == 2 and all(type(v) is int and v > 0 for v in wh):
                image_wh = wh
            else:
                errors.append(f"reconstruction.source.image_size_wh: must be [width, height] positive ints (got {wh!r})")
            try:
                if "video_sha256" in source and isinstance(source["video_sha256"], str):
                    source["source_id"] = source_id(source)
            except ValueError as exc:
                errors.append(f"reconstruction.source.source_id: {exc}")

        raw_hands = reconstruction.get("hands", [])
        if not isinstance(raw_hands, list):
            errors.append(f"reconstruction.hands: must be a list (got {type(raw_hands).__name__})")
        else:
            for idx, hand_row in enumerate(raw_hands):
                hpath = f"reconstruction.hands[{idx}]"
                if not isinstance(hand_row, dict):
                    errors.append(f"{hpath}: must be an object/dict (got {type(hand_row).__name__})")
                    continue
                if hand_row.get("side") not in HAND_SIDES:
                    errors.append(f'{hpath}.side: got {hand_row.get("side")!r}; allowed: {HAND_SIDES}')
                if frame_count is not None:
                    hframe = hand_row.get("frame")
                    if type(hframe) is not int or not (0 <= hframe < frame_count):
                        errors.append(f"{hpath}.frame: must be an int in [0, {frame_count - 1}] (got {hframe!r})")
                if "visible_extent" in hand_row and hand_row.get("visible_extent") not in VISIBLE_EXTENTS:
                    errors.append(
                        f'{hpath}.visible_extent: invalid hand visibility {hand_row.get("visible_extent")!r}; allowed: {VISIBLE_EXTENTS}'
                    )
                if "bbox_xyxy" in hand_row:
                    bbox = hand_row["bbox_xyxy"]
                    if (
                        not isinstance(bbox, list)
                        or len(bbox) != 4
                        or not all(type(v) in (int, float) and math.isfinite(v) for v in bbox)
                        or not (bbox[0] < bbox[2] and bbox[1] < bbox[3])
                    ):
                        errors.append(f"{hpath}.bbox_xyxy: must be finite [x0, y0, x1, y1] with x0 < x1 and y0 < y1")

        raw_objects = reconstruction.get("objects", [])
        if not isinstance(raw_objects, list):
            errors.append(f"reconstruction.objects: must be a list (got {type(raw_objects).__name__})")
        else:
            requests = raw_objects
            for idx, obj_row in enumerate(raw_objects):
                opath = f"reconstruction.objects[{idx}]"
                if not isinstance(obj_row, dict):
                    errors.append(f"{opath}: must be an object/dict (got {type(obj_row).__name__})")
                    continue
                role = obj_row.get("role")
                if not isinstance(role, str) or not role.strip():
                    errors.append(f"{opath}.role: must be a nonempty string entity ID")
                else:
                    roles.append(role)
                if frame_count is not None:
                    oframe = obj_row.get("frame")
                    if type(oframe) is not int or not (0 <= oframe < frame_count):
                        errors.append(f"{opath}.frame: must be an int in [0, {frame_count - 1}] (got {oframe!r})")
                if "visible_extent" in obj_row and obj_row.get("visible_extent") not in VISIBLE_EXTENTS:
                    errors.append(f'{opath}.visible_extent: got {obj_row.get("visible_extent")!r}; allowed: {VISIBLE_EXTENTS}')
                if "points_uv" in obj_row and "point_labels" in obj_row:
                    pts, lbls = obj_row["points_uv"], obj_row["point_labels"]
                    if (
                        not isinstance(pts, list)
                        or not isinstance(lbls, list)
                        or not pts
                        or len(pts) != len(lbls)
                        or any(type(v) is not int or v not in (0, 1) for v in lbls)
                    ):
                        errors.append(
                            f"{opath}.points_uv / point_labels: must be nonempty equal-length lists with point_labels in (0, 1)"
                        )

        if len(roles) != len(set(roles)):
            dups = sorted({r for r in roles if roles.count(r) > 1})
            errors.append(f"reconstruction.objects: duplicate roles {dups}; unique entity roles required")

    explicit = "scene_entities" in hints
    scene_entities = hints.get("scene_entities")
    scene_entities_is_dict = isinstance(scene_entities, dict)
    if explicit:
        validate_scene_entities(
            scene_entities, roles if isinstance((reconstruction or {}).get("objects", []), list) else None, errors=errors
        )

    if isinstance(reconstruction, dict):
        raw_rels = reconstruction.get("relations", [])
        if not isinstance(raw_rels, list):
            errors.append(f"reconstruction.relations: must be a list (got {type(raw_rels).__name__})")
        else:
            for idx, relation in enumerate(raw_rels):
                rpath = f"reconstruction.relations[{idx}]"
                if not isinstance(relation, dict):
                    errors.append(f"{rpath}: must be an object/dict (got {type(relation).__name__})")
                    continue
                extra_rel = set(relation) - {"phase", "subject", "relation", "object", "evidence", "note"}
                if extra_rel:
                    hint_msg = (
                        "; supported_by frame intervals belong in registration.relations"
                        if extra_rel & {"kind", "target", "frames"}
                        else ""
                    )
                    errors.append(
                        f"{rpath}: unsupported fields {sorted(extra_rel)} (allowed: ['evidence', 'note', 'object', 'phase', 'relation', 'subject']){hint_msg}"
                    )
                subj = relation.get("subject")
                obj_end = relation.get("object")
                if not isinstance(subj, str) or not subj.strip():
                    errors.append(f"{rpath}.subject: must be a nonempty entity ID string")
                if not isinstance(obj_end, str) or not obj_end.strip():
                    errors.append(f"{rpath}.object: must be a nonempty entity ID string")
                if explicit and isinstance(subj, str) and isinstance(obj_end, str) and (subj not in roles or obj_end not in roles):
                    errors.append(
                        f"{rpath}: relation endpoints ({subj!r}, {obj_end!r}) must be declared scene entity IDs {sorted(set(roles))}"
                    )

    interaction = hints.get("interaction")
    if not isinstance(interaction, dict):
        errors.append(f"interaction: required object/dict (got {type(interaction).__name__})")
    else:
        require_keys(
            interaction,
            {"hand", "hands", "phases", "phases_by_hand", "primary_object", "primary_target"},
            "interaction",
            errors=errors,
        )
        sides = participating_hands(hints, errors=errors)
        if sides:
            interaction["hand"] = sides[0]
            scoped = phases_by_hand(hints, errors=errors)
            interaction["phases"] = scoped.get(interaction["hand"], [])
            known_entities = scene_entities if scene_entities_is_dict else roles
            for side_key, rows in scoped.items():
                for p_idx, phase in enumerate(rows):
                    ppath = f"interaction.phases_by_hand.{side_key}[{p_idx}]"
                    if not isinstance(phase, dict) or "source_frames" not in phase:
                        errors.append(f"{ppath}: interaction phase requires source_frames [start, end]")
                        continue
                    require_keys(phase, {"id", "mode", "source_frames", "regions", "evidence", "finger_review"}, ppath, errors=errors)
                    if "evidence" in phase and not (isinstance(phase["evidence"], str) and phase["evidence"].strip()):
                        errors.append(f"{ppath}.evidence: must be a nonempty source observation string")
                    sf = phase["source_frames"]
                    if (
                        not isinstance(sf, list)
                        or len(sf) != 2
                        or type(sf[0]) is not int
                        or type(sf[1]) is not int
                        or (frame_count is not None and not (0 <= sf[0] <= sf[1] < frame_count))
                        or (frame_count is None and not (0 <= sf[0] <= sf[1]))
                    ):
                        errors.append(f"{ppath}.source_frames: invalid phase source frame range {sf!r}")
                    if "finger_review" in phase:
                        try:
                            validate_finger_review(phase["finger_review"], known_entities)
                        except ValueError as exc:
                            errors.append(f"{ppath}.finger_review: {exc}")
                    if set(phase) - {"finger_review"} == {"source_frames", "evidence"}:
                        continue
                    if phase.get("mode") not in PHASE_MODES:
                        errors.append(
                            f'{ppath}.mode: structured interaction phases require mode in {PHASE_MODES} (got {phase.get("mode")!r})'
                        )
                    if not isinstance(phase.get("regions"), dict):
                        errors.append(f"{ppath}.regions: structured interaction phases require a regions mapping")
                    else:
                        for region, hint in phase["regions"].items():
                            rpath = f"{ppath}.regions.{region}"
                            if region not in HAND_REGIONS:
                                errors.append(f"{rpath}: unknown hand region {region!r}; allowed: {HAND_REGIONS}")
                                continue
                            if require_keys(hint, {"participation", "evidence", "target", "surface", "note"}, rpath, errors=errors):
                                if scene_entities_is_dict and hint.get("target") is not None and hint["target"] not in scene_entities:
                                    errors.append(f'{rpath}.target: refers to undeclared scene entity {hint["target"]!r}')
        if not explicit or scene_entities_is_dict:
            bank_object(hints, errors=errors)
            contact_target(hints, errors=errors)

    if "expected_working_parts" in hints:
        try:
            source_expectations(hints["expected_working_parts"], roles)
        except ValueError as exc:
            errors.append(f"expected_working_parts: {exc}")

    if "receptacle_target" in hints:
        rt = hints["receptacle_target"]
        if validate_receptacle_target(rt, errors=errors):
            if rt["hint_role"] not in roles:
                errors.append(f"receptacle_target.hint_role: {rt['hint_role']!r} does not identify a current object")
            elif (
                scene_entities_is_dict
                and isinstance(scene_entities.get(rt["hint_role"]), dict)
                and scene_entities[rt["hint_role"]].get("role") != "receptacle"
            ):
                errors.append(
                    f"receptacle_target.hint_role: conflicts with scene_entities.{rt['hint_role']}.role={scene_entities[rt['hint_role']].get('role')!r} (expected 'receptacle')"
                )

    registration = hints.get("registration", {})
    if not isinstance(registration, dict):
        errors.append(f"registration: must be an object/dict (got {type(registration).__name__})")
    else:
        require_keys(
            registration,
            {"objects", "support_plane", "gravity_camera_prior", "relations", "motion", "mesh_anchors"},
            "registration",
            errors=errors,
        )
        if registration.get("gravity_camera_prior") is not None:
            gp = registration["gravity_camera_prior"]
            if (
                not isinstance(gp, dict)
                or set(gp) != {"direction", "evidence"}
                or not isinstance(gp["evidence"], str)
                or not gp["evidence"].strip()
                or not isinstance(gp["direction"], list)
                or len(gp["direction"]) != 3
                or not all(type(v) in (int, float) and math.isfinite(v) for v in gp["direction"])
            ):
                errors.append(
                    "registration.gravity_camera_prior: requires exact fields ['direction', 'evidence'] with finite 3D direction and nonempty evidence"
                )

        rigid_ids = roles if explicit else [r for r in roles if r != "table"]
        if "objects" not in registration:
            objects = [
                {
                    "id": r,
                    "static": explicit
                    and scene_entities_is_dict
                    and isinstance(scene_entities.get(r), dict)
                    and scene_entities[r].get("kind") == "static",
                    "resting_pose": "unknown",
                }
                for r in rigid_ids
            ]
            registration["objects"] = objects
        else:
            objects = registration["objects"]

        registered_ids = []
        if not isinstance(objects, list):
            errors.append(f"registration.objects: must be a list of objects (got {type(objects).__name__})")
        else:
            if not explicit and (not objects or "object" not in [o.get("id") for o in objects if isinstance(o, dict)]):
                errors.append("registration.objects: manipulated object anchor required")
            seen_reg_ids = set()
            for idx, obj in enumerate(objects):
                opath = f"registration.objects[{idx}]"
                if not require_keys(obj, set(REGISTRATION_OBJECT_KEYS), opath, errors=errors):
                    if not isinstance(obj, dict):
                        continue
                oid = obj.get("id")
                if not isinstance(oid, str) or not oid:
                    errors.append(f"{opath}.id: must be a nonempty registered entity ID string")
                else:
                    if oid in seen_reg_ids:
                        errors.append(f"{opath}.id: duplicate registration object {oid!r}")
                    seen_reg_ids.add(oid)
                    registered_ids.append(oid)
                    if oid not in rigid_ids:
                        errors.append(f"{opath}.id: object has no anchor: {oid}")
                if "static" not in obj:
                    obj["static"] = False
                elif type(obj["static"]) is not bool:
                    errors.append(
                        f'{opath}.static: must be a boolean (got {obj["static"]!r}); static is a reference-fitting assumption only'
                    )
                if "resting_pose" not in obj:
                    obj["resting_pose"] = "unknown"
                elif obj["resting_pose"] not in RESTING_POSES:
                    errors.append(f'{opath}.resting_pose: got {obj["resting_pose"]!r}; allowed: {RESTING_POSES}')
            if rigid_ids and set(registered_ids) != set(rigid_ids):
                missing = sorted(set(rigid_ids) - set(registered_ids))
                extra = sorted(set(registered_ids) - set(rigid_ids))
                errors.append(
                    f"registration.objects: every declared rigid role must be registered (missing={missing}, extra={extra})"
                )

        support = registration.get("support_plane")
        support_valid_dict = False
        if support is not None:
            allowed_support = {"frame", "polygon_uv", "evidence", "basis", "note"} | ({"entity_id"} if explicit else set())
            if not isinstance(support, dict):
                errors.append(
                    f"registration.support_plane: must be an object/dict or null (got {type(support).__name__}); allowed fields: {sorted(allowed_support)}"
                )
            else:
                support_valid_dict = True
                require_keys(support, allowed_support, "registration.support_plane", errors=errors)
                if support.get("basis") != "reviewed_rgb_polygon" or support.get("evidence") != "visible":
                    errors.append(
                        "registration.support_plane: support plane must come from a visible RGB polygon (basis='reviewed_rgb_polygon', evidence='visible')"
                    )
                if "frame" not in support or type(support.get("frame")) is not int or (
                    frame_count is not None and not (0 <= support["frame"] < frame_count)
                ):
                    errors.append(
                        f'registration.support_plane.frame: must be an int in [0, {(frame_count - 1) if frame_count is not None else "N-1"}]'
                    )
                poly = support.get("polygon_uv")
                if not isinstance(poly, list) or len(poly) < 3 or any(
                    not isinstance(pt, list)
                    or len(pt) != 2
                    or not all(type(v) in (int, float) and math.isfinite(v) for v in pt)
                    or (image_wh is not None and not (0 <= pt[0] < image_wh[0] and 0 <= pt[1] < image_wh[1]))
                    for pt in poly
                ):
                    errors.append(
                        "registration.support_plane.polygon_uv: must be a list of >=3 finite [u, v] points inside image_size_wh"
                    )

        raw_reg_rels = registration.get("relations", [])
        if not isinstance(raw_reg_rels, list):
            errors.append(f"registration.relations: must be a list (got {type(raw_reg_rels).__name__})")
        else:
            if explicit and support_valid_dict:
                plane_ids = {
                    r.get("target")
                    for r in raw_reg_rels
                    if isinstance(r, dict) and r.get("kind") == "supported_by" and isinstance(r.get("target"), str)
                }
                if isinstance(support.get("entity_id"), str):
                    plane_ids.add(support["entity_id"])
                if len(plane_ids) > 1:
                    expected_target = support.get("entity_id")
                    expected_note = (
                        f"; expected only {expected_target!r}"
                        if isinstance(expected_target, str) and expected_target
                        else ""
                    )
                    errors.append(
                        f"registration.relations / registration.support_plane: single support plane expected per reconstruction "
                        f"(found multiple targets {sorted(plane_ids)}{expected_note})"
                    )
            for idx, relation in enumerate(raw_reg_rels):
                rpath = f"registration.relations[{idx}]"
                if not isinstance(relation, dict):
                    errors.append(f"{rpath}: must be an object/dict (got {type(relation).__name__})")
                    continue
                require_keys(relation, {"kind", "subject", "target", "frames", "enforcement"}, rpath, errors=errors)
                if relation.get("kind") != "supported_by" or not support_valid_dict:
                    errors.append(
                        f"{rpath}: only kind='supported_by' with a registered registration.support_plane is admitted"
                    )
                if relation.get("subject") not in registered_ids:
                    errors.append(f'{rpath}.subject: {relation.get("subject")!r} is not a reconstructed object')
                if not isinstance(relation.get("target"), str) or not relation.get("target", "").strip():
                    errors.append(f"{rpath}.target: must be a nonempty support plane entity ID string")
                rframes = relation.get("frames")
                if (
                    not isinstance(rframes, list)
                    or len(rframes) != 2
                    or type(rframes[0]) is not int
                    or type(rframes[1]) is not int
                    or (frame_count is not None and not (0 <= rframes[0] <= rframes[1] < frame_count))
                    or (frame_count is None and not (0 <= rframes[0] <= rframes[1]))
                ):
                    errors.append(
                        f'{rpath}.frames: must be [first, last] ints within [0, {(frame_count - 1) if frame_count is not None else "N-1"}]'
                    )

        if explicit and scene_entities_is_dict:
            planar = [
                name
                for name, spec in scene_entities.items()
                if isinstance(spec, dict) and spec.get("collision_representation") == "support_plane"
            ]
            if planar and (len(planar) != 1 or not support_valid_dict or support.get("entity_id") != planar[0]):
                errors.append(
                    f"scene_entities / registration.support_plane: collision_representation='support_plane' on {planar} requires registration.support_plane.entity_id to match that single entity"
                )

        hints["registration"] = registration

    return errors
