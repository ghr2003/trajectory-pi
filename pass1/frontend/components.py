"""Thin SHA-256 artifact binding and frontend manifest inspection utilities."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    with Path(path).open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def artifact(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": sha(path)}


def checked(entry):
    path = Path(entry["path"])
    if not path.is_absolute() or sha(path) != entry["sha256"]:
        raise ValueError(f"Changed or unbound component {path}")
    return path


def mesh_appearance(path):
    from pass1.geometry.appearance import appearance_dependencies

    return {relative: artifact(source) for relative, source in appearance_dependencies(path).items()}


def identifier(name):
    if not isinstance(name, str) or name == "robot" or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name):
        raise ValueError(f"Invalid component ID {name!r}")
    return name


def from_frontend(path, source_hash):
    """Read bound camera, hand, mask, and mesh records from a completed Pass-1 frontend manifest."""
    front = read(path)
    if (
        front.get("status") not in ("conversion_complete", "observations_complete")
        or front.get("source", {}).get("video_sha256") != source_hash
    ):
        raise ValueError("Base frontend is incomplete or belongs to another video")
    files = front["artifacts"]
    for key in ("timeline", "intrinsics", "camera"):
        if key in files:
            checked(files[key])
    receipt = artifact(path)
    hints = read(checked(files["hints"]))
    anchors = {a["role"]: a for a in hints["reconstruction"]["objects"]}
    from .contracts import mesh_anchor

    camera = {
        k: files[key]
        for k, key in [
            ("camera", "camera"),
            ("intrinsics", "intrinsics"),
            ("intrinsics_provenance", "intrinsics_provenance"),
            ("camera_metadata", "camera_provenance"),
        ]
        if key in files
    }
    objects = {}
    for obj in front.get("objects", ()):
        name = identifier(obj["id"])
        frames = []
        for entry in obj.get("masks", ()):
            p = checked(entry)
            match = re.fullmatch(r"frame_(\d+)_masks", p.parent.name)
            if not match or p.name != name + ".png":
                raise ValueError("Unexpected mask naming in completed frontend")
            frames.append(dict(frame=int(match[1]), path=str(p), sha256=entry["sha256"]))
        raw_mesh = checked(obj["raw_mesh"])
        if "layout" in obj and obj["layout"] is not None:
            checked(obj["layout"])
        prompt = anchors.get(name, {"role": name, "frame": 0, "visible_extent": "unknown"})
        reviewed = mesh_anchor(hints, prompt)
        mesh_entry = dict(
            mesh=obj["raw_mesh"],
            layout=obj.get("layout"),
            mask_receipt=receipt,
            entity=name,
            receipt=receipt,
            frame=int(reviewed.get("frame", 0)),
            visible_extent=reviewed.get("visible_extent", "unknown"),
        )
        appearance = mesh_appearance(raw_mesh)
        if appearance:
            mesh_entry["appearance"] = appearance
        objects[name] = dict(
            mask=dict(
                frames=frames,
                receipt=receipt,
                entity=name,
                prompt_frame=int(prompt.get("frame", 0)),
                visible_extent=prompt.get("visible_extent", "unknown"),
                prompt=prompt,
            ),
            mesh=mesh_entry,
        )
    return dict(camera=dict(camera, receipt=receipt), objects=objects)
