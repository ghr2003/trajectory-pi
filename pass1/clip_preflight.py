"""Read-only source-provenance extraction, cross-split leakage guard, and hand-completeness preflight.

Strictly factual and white-box:
- Distinguishes per-sequence annotation identity (`source.dataset`, `source.sequence`, per-entry
  `entry_sha256` or per-sequence file `sha256`) from whole-dataset archive hashes (`.zip`/`.tar`).
- Hard-blocks cross-split leakage using the UNION of `clip.json` provenance and manifest declarations,
  normalizing case (`.lower()`) and treating symlinked/corrupt `clip.json` or manifest-vs-clip
  disagreements as explicit hard violations.
- Inspects exported clip trajectories and (when available) OakInk2 source `raw_mano`/`raw_smplx`
  annotations to quarantine ambiguous single-hand exports (`needs_review`) without fabricating
  arbitrary motion or stride constants.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

_ARCHIVE_SUFFIXES: tuple[str, ...] = (".zip", ".tar", ".tgz", ".tar.gz", ".tar.bz2", ".tar.xz")


def _canonical_sha256(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _is_archive_path(path_str: str | None) -> bool:
    s = str(path_str or "").strip().lower()
    return any(s.endswith(suf) for suf in _ARCHIVE_SUFFIXES)


def _norm_str(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    return s if s else None


def _norm_lower(val: Any) -> str | None:
    s = _norm_str(val)
    return s.lower() if s is not None else None


def _norm_source_path(path_str: str | None) -> str | None:
    s = _norm_str(path_str)
    if not s:
        return None
    p = Path(s)
    try:
        return str(p.resolve()) if p.exists() else str(p)
    except OSError:
        return s


def canonical_obj_mesh_sha256(obj_path: str | Path, *, quant_scale: float = 1_000_000.0) -> str:
    """Compute a filename-, comment-, and vertex/face/N-gon-cyclic-permutation-invariant SHA-256 of an ``.obj`` mesh.

    - Ignores filename, comments (``#``), object/group/material/normal/texcoord lines, and whitespace formatting.
    - Rejects non-finite coordinates, empty meshes, and meshes with zero non-degenerate triangles.
    - Quantizes vertices onto a 1-micrometer integer grid (``quant_scale=1e6``) so ``1.0`` vs ``1.000000`` and
      ``-0.0`` vs ``+0.0`` hash identically.
    - Sorts unique vertices lexicographically, rotates every polygon to start at its smallest canonical vertex index
      before fan triangulation (making N-gon triangulation invariant to cyclic vertex shift while preserving winding),
      drops degenerate triangles, deduplicates identical faces, and sorts faces lexicographically.
    """
    import math

    p = Path(obj_path)
    if p.is_symlink():
        raise PermissionError(f"Symlink forbidden for OBJ mesh hashing: {p}")
    if not p.is_file():
        raise FileNotFoundError(f"OBJ mesh not found: {p}")

    raw_verts: list[tuple[int, int, int]] = []
    raw_polys: list[list[int]] = []
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        body = line.split("#", 1)[0].strip()
        if not body:
            continue
        parts = body.split()
        tag = parts[0]
        if tag == "v" and len(parts) >= 4:
            fx, fy, fz = float(parts[1]), float(parts[2]), float(parts[3])
            if not (math.isfinite(fx) and math.isfinite(fy) and math.isfinite(fz)):
                raise ValueError(f"Non-finite vertex coordinate in OBJ {p.name}: {line.strip()!r}")
            raw_verts.append((
                int(round(fx * quant_scale)),
                int(round(fy * quant_scale)),
                int(round(fz * quant_scale)),
            ))
        elif tag == "f" and len(parts) >= 4:
            idxs: list[int] = []
            n_v = len(raw_verts)
            for tok in parts[1:]:
                vi = int(tok.split("/", 1)[0])
                if vi == 0:
                    raise ValueError(f"Invalid 0 vertex index in OBJ {p.name}")
                resolved = vi - 1 if vi > 0 else n_v + vi
                if not (0 <= resolved < n_v):
                    raise ValueError(f"Out-of-range vertex index {vi} in OBJ {p.name} (n_v={n_v})")
                idxs.append(resolved)
            raw_polys.append(idxs)

    if not raw_verts or not raw_polys:
        raise ValueError(f"Empty OBJ mesh (vertices={len(raw_verts)}, faces={len(raw_polys)}): {p.name}")

    unique_verts = sorted(set(raw_verts))
    vert_to_canon = {v: i for i, v in enumerate(unique_verts)}
    old_to_canon = [vert_to_canon[v] for v in raw_verts]

    canon_tris_set: set[tuple[int, int, int]] = set()
    for poly in raw_polys:
        c_poly_raw = [old_to_canon[i] for i in poly]
        # Collapse consecutive duplicate canonical vertices (including wrap-around)
        c_poly: list[int] = []
        for idx in c_poly_raw:
            if not c_poly or c_poly[-1] != idx:
                c_poly.append(idx)
        if len(c_poly) > 1 and c_poly[0] == c_poly[-1]:
            c_poly.pop()
        if len(c_poly) < 3:
            continue
        # Rotate polygon so minimum canonical vertex index sits at position 0 (makes N-gon fan triangulation cyclic-invariant!)
        min_pos = min(range(len(c_poly)), key=lambda i: c_poly[i])
        if min_pos:
            c_poly = c_poly[min_pos:] + c_poly[:min_pos]
        anchor = c_poly[0]
        for k in range(1, len(c_poly) - 1):
            ca, cb, cc = anchor, c_poly[k], c_poly[k + 1]
            if ca == cb or cb == cc or ca == cc:
                continue
            if ca <= cb and ca <= cc:
                canon_tris_set.add((ca, cb, cc))
            elif cb <= ca and cb <= cc:
                canon_tris_set.add((cb, cc, ca))
            else:
                canon_tris_set.add((cc, ca, cb))

    if not canon_tris_set:
        raise ValueError(f"OBJ mesh contains zero non-degenerate triangles: {p.name}")
    canon_tris = sorted(canon_tris_set)

    h = hashlib.sha256()
    h.update(f"canonical_obj_mesh.v2|V={len(unique_verts)}|F={len(canon_tris)}\n".encode("ascii"))
    for vx, vy, vz in unique_verts:
        h.update(f"v {vx} {vy} {vz}\n".encode("ascii"))
    for fa, fb, fc in canon_tris:
        h.update(f"f {fa} {fb} {fc}\n".encode("ascii"))
    return h.hexdigest()


def extract_clip_mesh_info(clip_dir: str | Path) -> tuple[dict[str, str], list[str]]:
    """Scan ``.obj`` files (case-insensitive) inside ``clip_dir``; return ``(digests_by_rel, errors)`` without swallowing failures."""
    raw_dir = Path(clip_dir)
    if raw_dir.is_symlink():
        return {}, [f"symlink_clip_dir:{raw_dir}"]
    if not raw_dir.is_dir():
        return {}, []
    clip_p = raw_dir.resolve()
    out: dict[str, str] = {}
    errors: list[str] = []
    for p in sorted(clip_p.rglob("*")):
        if p.suffix.lower() != ".obj":
            continue
        rel = p.relative_to(clip_p).as_posix()
        if p.is_symlink():
            errors.append(f"symlink_obj_mesh:{rel}")
            continue
        if not p.is_file():
            continue
        try:
            out[rel] = canonical_obj_mesh_sha256(p)
        except Exception as exc:
            errors.append(f"corrupt_obj_mesh:{rel}:{type(exc).__name__}:{exc}")
    return out, errors


def extract_clip_mesh_digests(clip_dir: str | Path) -> dict[str, str]:
    """Scan non-symlink ``.obj`` files (case-insensitive) inside ``clip_dir`` and return ``{rel_posix: canonical_mesh_sha256}``."""
    digests, _errors = extract_clip_mesh_info(clip_dir)
    return digests


def extract_clip_source_provenance(clip_dir: str | Path) -> dict[str, Any]:
    """Extract authoritative source-sequence provenance from ``<clip_dir>/clip.json`` safely."""
    raw_dir = Path(clip_dir)
    if raw_dir.is_symlink():
        return {
            "clip_dir": str(raw_dir),
            "clip_id": raw_dir.name,
            "has_clip_json": False,
            "clip_json_is_symlink": True,
            "clip_json_error": f"symlink_clip_dir:{raw_dir}",
            "source_dataset": None,
            "source_sequence_id": None,
            "source_sequence_key": None,
            "source_path": None,
            "source_path_norm": None,
            "is_archive_source": False,
            "source_annotation_sha256": None,
            "hands": [],
            "objects": [],
            "mesh_sha256_by_file": {},
            "mesh_sha256_set": [],
            "mesh_errors": [f"symlink_clip_dir:{raw_dir}"],
            "frame_range": None,
            "mocap_frame_range": None,
            "fps": None,
            "source_fps": None,
            "subsample_stride": None,
            "object_selection_mode": None,
        }
    clip_p = raw_dir.resolve()
    clip_json = clip_p / "clip.json"
    base_empty: dict[str, Any] = {
        "clip_dir": str(clip_p),
        "clip_id": clip_p.name,
        "has_clip_json": False,
        "clip_json_is_symlink": False,
        "clip_json_error": None,
        "source_dataset": None,
        "source_sequence_id": None,
        "source_sequence_key": None,
        "source_path": None,
        "source_path_norm": None,
        "is_archive_source": False,
        "source_annotation_sha256": None,
        "hands": [],
        "objects": [],
        "mesh_sha256_by_file": {},
        "mesh_sha256_set": [],
        "mesh_errors": [],
        "frame_range": None,
        "mocap_frame_range": None,
        "fps": None,
        "source_fps": None,
        "subsample_stride": None,
        "object_selection_mode": None,
    }
    if clip_json.is_symlink():
        return {**base_empty, "clip_json_is_symlink": True, "clip_json_error": "symlink_clip_json"}
    if not clip_json.is_file():
        return base_empty

    try:
        doc = json.loads(clip_json.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return {**base_empty, "clip_json_error": f"{type(exc).__name__}: {exc}"}
    if not isinstance(doc, Mapping):
        return {**base_empty, "clip_json_error": "clip_json_not_object"}

    src = doc.get("source") if isinstance(doc.get("source"), Mapping) else {}
    dataset = _norm_lower(src.get("dataset") or doc.get("dataset"))
    sequence = _norm_str(src.get("sequence") or doc.get("sequence"))
    source_path = _norm_str(src.get("path"))
    is_archive = _is_archive_path(source_path)
    source_path_norm = None if is_archive else _norm_source_path(source_path)

    # Distinguish per-sequence digests from whole-dataset archive hashes.
    ann_sha: str | None = None
    entry_sha = src.get("entry_sha256")
    if isinstance(entry_sha, Mapping) and entry_sha:
        clean_entries = {str(k): str(v).strip().lower() for k, v in sorted(entry_sha.items()) if str(v).strip()}
        if clean_entries:
            ann_sha = _canonical_sha256(clean_entries)
    elif not is_archive:
        ann_sha = _norm_lower(src.get("sha256"))

    seq_key = f"{dataset or 'unknown'}::{sequence}" if sequence else None
    hands_raw = doc.get("hands")
    hands = [str(h).strip().lower() for h in hands_raw] if isinstance(hands_raw, (list, tuple)) else []
    objs_raw = doc.get("objects")
    if isinstance(objs_raw, Mapping):
        objects = sorted(str(k) for k in objs_raw.keys())
    elif isinstance(objs_raw, (list, tuple)):
        objects = [str(x) for x in objs_raw]
    else:
        objects = []

    raw_stride = src.get("subsample_stride")
    stride_val = int(raw_stride) if (isinstance(raw_stride, int) and not isinstance(raw_stride, bool) and raw_stride > 0) else None
    mesh_by_file, mesh_errors = extract_clip_mesh_info(clip_p)

    return {
        "clip_dir": str(clip_p),
        "clip_id": _norm_str(doc.get("clip_id")) or clip_p.name,
        "has_clip_json": True,
        "clip_json_is_symlink": False,
        "clip_json_error": None,
        "source_dataset": dataset,
        "source_sequence_id": sequence,
        "source_sequence_key": seq_key,
        "source_path": source_path,
        "source_path_norm": source_path_norm,
        "is_archive_source": is_archive,
        "source_annotation_sha256": ann_sha,
        "hands": hands,
        "objects": objects,
        "mesh_sha256_by_file": mesh_by_file,
        "mesh_sha256_set": sorted(set(mesh_by_file.values())),
        "mesh_errors": mesh_errors,
        "frame_range": list(src["frame_range"]) if isinstance(src.get("frame_range"), (list, tuple)) else None,
        "mocap_frame_range": (
            list(src["mocap_frame_range"]) if isinstance(src.get("mocap_frame_range"), (list, tuple)) else None
        ),
        "fps": float(src["fps"]) if isinstance(src.get("fps"), (int, float)) and not isinstance(src.get("fps"), bool) else None,
        "source_fps": (
            float(src["source_fps"])
            if isinstance(src.get("source_fps"), (int, float)) and not isinstance(src.get("source_fps"), bool)
            else None
        ),
        "subsample_stride": stride_val,
        "object_selection_mode": _norm_str(src.get("object_selection_mode")),
    }


def check_cross_split_source_isolation(
    cases: Sequence[Mapping[str, Any]],
    *,
    authorized_history_sources: Sequence[Mapping[str, Any]] = (),
    corpus_mesh_digests: Mapping[str, Sequence[str]] | None = None,
    min_unseen_mesh_fraction: float | None = None,
) -> dict[str, Any]:
    """Verify strict source-recording isolation AND stratified canonical ``mesh_sha256`` tracking.

    Checks the UNION of ``clip.json`` provenance and manifest declarations (never allowing manifest
    overrides to hide a ``clip.json`` sequence or digest), rejects symlinked/corrupt ``clip.json``,
    normalizes dataset/digest casing, and checks non-archive source file path collisions.

    Separately stratifies sealed cases by canonical ``mesh_sha256`` (invariant to ``.obj`` renaming,
    comment edits, and vertex/face permutation) into ``unseen_mesh`` vs ``familiar_mesh_unseen_sequence``
    without banning legitimate familiar-object transfer tests unless ``min_unseen_mesh_fraction`` is set.
    """
    dev_seq_keys: dict[str, list[str]] = {}
    dev_ann_shas: dict[str, list[str]] = {}
    dev_src_paths: dict[str, list[str]] = {}
    dev_families: dict[str, list[str]] = {}
    dev_mesh_shas: dict[str, list[str]] = {}
    if isinstance(corpus_mesh_digests, Mapping):
        for msha, tags in corpus_mesh_digests.items():
            clean_sha = str(msha or "").strip().lower()
            if clean_sha:
                dev_mesh_shas.setdefault(clean_sha, []).extend(str(t) for t in (tags or ()))
    provenance_by_case: dict[str, dict[str, Any]] = {}
    violations: list[dict[str, Any]] = []
    hard_real_violations: list[dict[str, Any]] = []

    def _resolve_entry_prov(entry: Mapping[str, Any], tag: str) -> dict[str, Any]:
        cpath = entry.get("clip_path") or entry.get("clip_dir")
        prov = extract_clip_source_provenance(cpath) if cpath else {
            "clip_dir": None,
            "clip_id": _norm_str(entry.get("case_id")),
            "has_clip_json": False,
            "clip_json_is_symlink": False,
            "clip_json_error": None,
            "source_dataset": None,
            "source_sequence_id": None,
            "source_sequence_key": None,
            "source_path": None,
            "source_path_norm": None,
            "is_archive_source": False,
            "source_annotation_sha256": None,
            "hands": [],
            "objects": [],
        }
        clip_ds = prov.get("source_dataset")
        clip_seq = prov.get("source_sequence_id")
        clip_ann = prov.get("source_annotation_sha256")
        clip_path_norm = prov.get("source_path_norm")

        man_ds = _norm_lower(entry.get("source_dataset"))
        man_seq = _norm_str(entry.get("source_sequence_id"))
        man_ann = _norm_lower(entry.get("source_annotation_sha256"))
        fam = _norm_str(entry.get("source_video_family_id") or entry.get("source_family_id"))

        # Untrusted / symlinked / corrupt clip.json is an explicit hard violation!
        if prov.get("clip_json_is_symlink") or prov.get("clip_json_error"):
            v = {
                "kind": "untrusted_or_symlink_clip_json",
                "case_id": tag,
                "sealed_case_id": tag,
                "collides_with": [],
                "error": prov.get("clip_json_error"),
            }
            violations.append(v)
            hard_real_violations.append(v)

        # Manifest MUST NEVER mask or contradict clip.json provenance!
        if clip_seq and man_seq and clip_seq != man_seq:
            v = {
                "kind": "manifest_vs_clip_provenance_mismatch",
                "case_id": tag,
                "sealed_case_id": tag,
                "collides_with": [],
                "field": "source_sequence_id",
                "clip_value": clip_seq,
                "manifest_value": man_seq,
            }
            violations.append(v)
            hard_real_violations.append(v)
        if clip_ann and man_ann and clip_ann != man_ann:
            v = {
                "kind": "manifest_vs_clip_provenance_mismatch",
                "case_id": tag,
                "sealed_case_id": tag,
                "collides_with": [],
                "field": "source_annotation_sha256",
                "clip_value": clip_ann,
                "manifest_value": man_ann,
            }
            violations.append(v)
            hard_real_violations.append(v)

        eff_ds = clip_ds or man_ds
        seq_keys: set[str] = set()
        if clip_seq:
            seq_keys.add(f"{(clip_ds or eff_ds or 'unknown')}::{clip_seq}")
        if man_seq:
            seq_keys.add(f"{(man_ds or eff_ds or 'unknown')}::{man_seq}")
        ann_shas: set[str] = set()
        if clip_ann:
            ann_shas.add(clip_ann)
        if man_ann:
            ann_shas.add(man_ann)

        out = dict(prov)
        out["source_dataset"] = eff_ds
        out["source_sequence_id"] = clip_seq or man_seq
        out["source_sequence_key"] = sorted(seq_keys)[0] if seq_keys else None
        out["source_sequence_keys_union"] = sorted(seq_keys)
        out["source_annotation_sha256"] = clip_ann or man_ann
        out["source_annotation_sha256_union"] = sorted(ann_shas)
        out["source_path_norm"] = clip_path_norm
        out["source_video_family_id"] = fam
        return out

    def _register_dev_side(p: Mapping[str, Any], tag: str) -> None:
        for sk in p.get("source_sequence_keys_union") or ():
            dev_seq_keys.setdefault(str(sk), []).append(tag)
        for ash in p.get("source_annotation_sha256_union") or ():
            dev_ann_shas.setdefault(str(ash), []).append(tag)
        if p.get("source_path_norm"):
            dev_src_paths.setdefault(str(p["source_path_norm"]), []).append(tag)
        if p.get("source_video_family_id"):
            dev_families.setdefault(str(p["source_video_family_id"]), []).append(tag)
        for msha in p.get("mesh_sha256_set") or ():
            clean_m = str(msha or "").strip().lower()
            if clean_m:
                dev_mesh_shas.setdefault(clean_m, []).append(tag)

    for idx, hist in enumerate(authorized_history_sources):
        tag = f"history:{_norm_str(hist.get('source_id') or hist.get('case_id') or f'item_{idx}')}"
        p = _resolve_entry_prov(hist, tag)
        _register_dev_side(p, tag)

    heldout_entries: list[tuple[str, str, dict[str, Any]]] = []
    blind_val_seq_keys: dict[str, list[str]] = {}
    blind_val_ann_shas: dict[str, list[str]] = {}
    blind_val_src_paths: dict[str, list[str]] = {}
    blind_val_families: dict[str, list[str]] = {}
    for cspec in cases:
        cid = str(cspec.get("case_id") or "")
        role = str(cspec.get("role") or "sealed").strip().lower()
        p = _resolve_entry_prov(cspec, cid)
        provenance_by_case[cid] = p
        if role == "dev":
            _register_dev_side(p, cid)
        elif role in ("sealed", "blind_val"):
            heldout_entries.append((cid, role, p))
            if role == "blind_val":
                for sk in p.get("source_sequence_keys_union") or ():
                    blind_val_seq_keys.setdefault(str(sk), []).append(cid)
                for ash in p.get("source_annotation_sha256_union") or ():
                    blind_val_ann_shas.setdefault(str(ash), []).append(cid)
                if p.get("source_path_norm"):
                    blind_val_src_paths.setdefault(str(p["source_path_norm"]), []).append(cid)
                if p.get("source_video_family_id"):
                    blind_val_families.setdefault(str(p["source_video_family_id"]), []).append(cid)

    for cid, role, p in heldout_entries:
        for skey in p.get("source_sequence_keys_union") or ():
            if skey in dev_seq_keys:
                v = {
                    "kind": "source_sequence_collision",
                    "sealed_case_id": cid,
                    "case_role": role,
                    "collides_with": sorted(set(dev_seq_keys[skey])),
                    "source_sequence_key": skey,
                    "source_dataset": p.get("source_dataset"),
                    "source_sequence_id": p.get("source_sequence_id"),
                }
                violations.append(v)
                hard_real_violations.append(v)
            if role == "sealed" and skey in blind_val_seq_keys:
                v = {
                    "kind": "blind_val_vs_sealed_sequence_collision",
                    "sealed_case_id": cid,
                    "case_role": role,
                    "collides_with": sorted(set(blind_val_seq_keys[skey])),
                    "source_sequence_key": skey,
                }
                violations.append(v)
                hard_real_violations.append(v)

        for asha in p.get("source_annotation_sha256_union") or ():
            if asha in dev_ann_shas:
                v = {
                    "kind": "source_annotation_digest_collision",
                    "sealed_case_id": cid,
                    "case_role": role,
                    "collides_with": sorted(set(dev_ann_shas[asha])),
                    "source_annotation_sha256": asha,
                }
                violations.append(v)
                hard_real_violations.append(v)
            if role == "sealed" and asha in blind_val_ann_shas:
                v = {
                    "kind": "blind_val_vs_sealed_annotation_collision",
                    "sealed_case_id": cid,
                    "case_role": role,
                    "collides_with": sorted(set(blind_val_ann_shas[asha])),
                    "source_annotation_sha256": asha,
                }
                violations.append(v)
                hard_real_violations.append(v)

        sp = p.get("source_path_norm")
        if sp and sp in dev_src_paths:
            v = {
                "kind": "source_path_collision",
                "sealed_case_id": cid,
                "case_role": role,
                "collides_with": sorted(set(dev_src_paths[sp])),
                "source_path_norm": sp,
            }
            violations.append(v)
            hard_real_violations.append(v)
        if role == "sealed" and sp and sp in blind_val_src_paths:
            v = {
                "kind": "blind_val_vs_sealed_path_collision",
                "sealed_case_id": cid,
                "case_role": role,
                "collides_with": sorted(set(blind_val_src_paths[sp])),
                "source_path_norm": sp,
            }
            violations.append(v)
            hard_real_violations.append(v)

        fam = p.get("source_video_family_id")
        if fam and fam in dev_families:
            violations.append({
                "kind": "source_family_collision",
                "sealed_case_id": cid,
                "case_role": role,
                "collides_with": sorted(set(dev_families[fam])),
                "source_video_family_id": fam,
            })
        if role == "sealed" and fam and fam in blind_val_families:
            violations.append({
                "kind": "blind_val_vs_sealed_family_collision",
                "sealed_case_id": cid,
                "case_role": role,
                "collides_with": sorted(set(blind_val_families[fam])),
                "source_video_family_id": fam,
            })

    sealed_entries = [(cid, p) for cid, _role, p in heldout_entries]

    # Stratified canonical mesh_sha256 isolation (distinguishes unseen_mesh vs familiar_mesh_unseen_sequence)
    mesh_strata_by_case: dict[str, dict[str, Any]] = {}
    unseen_mesh_cases: list[str] = []
    familiar_mesh_cases: list[str] = []
    unknown_mesh_cases: list[str] = []
    # Surface any corrupt or symlink OBJ files explicitly (never silently exclude broken meshes!)
    for cid, p in sorted(provenance_by_case.items()):
        for merr in p.get("mesh_errors") or ():
            violations.append({
                "kind": "corrupt_or_symlink_mesh_file",
                "case_id": cid,
                "sealed_case_id": cid,
                "collides_with": [],
                "error": str(merr),
            })

    for cid, p in sealed_entries:
        mset = sorted({str(x).strip().lower() for x in (p.get("mesh_sha256_set") or ()) if str(x).strip()})
        merrs = list(p.get("mesh_errors") or ())
        shared = {m: sorted(set(dev_mesh_shas[m])) for m in mset if m in dev_mesh_shas}
        if not mset or merrs:
            stratum = "mesh_unmeasured"
            unknown_mesh_cases.append(cid)
        elif shared:
            stratum = "familiar_mesh_unseen_sequence"
            familiar_mesh_cases.append(cid)
        else:
            stratum = "unseen_mesh"
            unseen_mesh_cases.append(cid)
        mesh_strata_by_case[cid] = {
            "stratum": stratum,
            "mesh_sha256_set": mset,
            "shared_mesh_sha256": shared,
            "mesh_errors": merrs,
        }

    # Denominator is ALL sealed_entries (never drop unmeasured/corrupt cases to inflate unseen_mesh_fraction!)
    total_sealed = len(sealed_entries)
    unseen_mesh_frac = (len(unseen_mesh_cases) / total_sealed) if total_sealed > 0 else None
    mesh_quota_ok = True
    if min_unseen_mesh_fraction is not None:
        if unseen_mesh_frac is None or unseen_mesh_frac + 1e-12 < float(min_unseen_mesh_fraction):
            mesh_quota_ok = False
            violations.append({
                "kind": "unseen_mesh_fraction_below_minimum",
                "sealed_case_id": "__aggregate__",
                "collides_with": familiar_mesh_cases + unknown_mesh_cases,
                "observed_unseen_mesh_fraction": unseen_mesh_frac,
                "min_unseen_mesh_fraction": float(min_unseen_mesh_fraction),
            })

    return {
        "ok": len(violations) == 0,
        "hard_real_source_ok": len(hard_real_violations) == 0,
        "mesh_quota_ok": mesh_quota_ok,
        "violations": violations,
        "hard_real_violations": hard_real_violations,
        "mesh_isolation": {
            "by_sealed_case": mesh_strata_by_case,
            "unseen_mesh_cases": unseen_mesh_cases,
            "familiar_mesh_cases": familiar_mesh_cases,
            "unknown_mesh_cases": unknown_mesh_cases,
            "unseen_mesh_fraction": round(unseen_mesh_frac, 4) if unseen_mesh_frac is not None else None,
            "min_unseen_mesh_fraction": float(min_unseen_mesh_fraction) if min_unseen_mesh_fraction is not None else None,
            "mesh_quota_ok": mesh_quota_ok,
        },
        "provenance_by_case": provenance_by_case,
    }


def _extract_oakink2_source_hand_evidence(
    pkl_path: Path,
    frame_ids: Sequence[int],
    object_raw_ids: Sequence[str],
) -> dict[str, Any]:
    """Read factual OakInk2 ``raw_mano``/``raw_smplx`` & ``obj_transf`` availability across ``frame_ids``."""
    import pickle

    try:
        with pkl_path.open("rb") as fh:
            ann = pickle.load(fh)
    except Exception as exc:
        return {"status": "unreadable_pickle", "error": f"{type(exc).__name__}: {exc}", "hands": {}}
    if not isinstance(ann, Mapping):
        return {"status": "unreadable_pickle", "error": f"expected Mapping, got {type(ann).__name__}", "hands": {}}

    raw_mano = ann.get("raw_mano") if isinstance(ann.get("raw_mano"), Mapping) else {}
    raw_smplx = ann.get("raw_smplx") if isinstance(ann.get("raw_smplx"), Mapping) else {}
    obj_transf = ann.get("obj_transf") if isinstance(ann.get("obj_transf"), Mapping) else {}

    n_req = len(frame_ids)
    obj_positions: dict[int, list[np.ndarray]] = {}
    for oid in object_raw_ids:
        omap = obj_transf.get(oid)
        if not isinstance(omap, Mapping):
            continue
        for fid in frame_ids:
            tf = omap.get(fid)
            if tf is None:
                continue
            arr = np.asarray(tf, dtype=np.float64)
            if arr.shape == (4, 4) and np.all(np.isfinite(arr)):
                obj_positions.setdefault(int(fid), []).append(arr[:3, 3])

    def _to_np(val: Any) -> np.ndarray | None:
        if val is None:
            return None
        if hasattr(val, "detach"):
            val = val.detach().cpu().numpy()
        arr = np.asarray(val, dtype=np.float64)
        return arr if arr.size > 0 else None

    hands_info: dict[str, Any] = {}
    for side, mano_k, smplx_k in (
        ("left", "lh", "left_hand_pose"),
        ("right", "rh", "right_hand_pose"),
    ):
        valid_mano = 0
        valid_smplx = 0
        wrist_tsls: list[np.ndarray] = []
        min_obj_dist: float | None = None
        for fid in frame_ids:
            m_entry = raw_mano.get(fid) if isinstance(raw_mano, Mapping) else None
            if isinstance(m_entry, Mapping):
                sub = m_entry.get(mano_k) or m_entry.get(side)
                tsl_arr: np.ndarray | None = None
                if isinstance(sub, Mapping):
                    tsl_arr = _to_np(sub.get("tsl") if "tsl" in sub else sub.get("trans"))
                else:
                    for fk in (f"{mano_k}__tsl", f"{side}_tsl", f"{mano_k}_tsl"):
                        if fk in m_entry:
                            tsl_arr = _to_np(m_entry.get(fk))
                            break
                if tsl_arr is not None and tsl_arr.reshape(-1).size >= 3 and np.all(np.isfinite(tsl_arr)):
                    valid_mano += 1
                    p3 = tsl_arr.reshape(-1)[:3]
                    wrist_tsls.append(p3)
                    for opos in obj_positions.get(int(fid), ()):
                        d = float(np.linalg.norm(p3 - opos))
                        if min_obj_dist is None or d < min_obj_dist:
                            min_obj_dist = d

            s_entry = raw_smplx.get(fid) if isinstance(raw_smplx, Mapping) else None
            if isinstance(s_entry, Mapping) and smplx_k in s_entry:
                hp = _to_np(s_entry.get(smplx_k))
                if hp is not None and np.all(np.isfinite(hp)):
                    valid_smplx += 1

        disp_m: float | None = None
        path_m: float | None = None
        if len(wrist_tsls) >= 2:
            pts = np.stack(wrist_tsls, axis=0)
            disp_m = float(np.linalg.norm(pts[-1] - pts[0]))
            path_m = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))

        hands_info[side] = {
            "n_frames_checked": n_req,
            "valid_mano_frames": valid_mano,
            "valid_mano_fraction": round(valid_mano / max(1, n_req), 4),
            "valid_smplx_frames": valid_smplx,
            "valid_smplx_fraction": round(valid_smplx / max(1, n_req), 4),
            "wrist_net_displacement_m": round(disp_m, 6) if disp_m is not None else None,
            "wrist_path_length_m": round(path_m, 6) if path_m is not None else None,
            "min_wrist_to_object_origin_m": round(min_obj_dist, 6) if min_obj_dist is not None else None,
        }

    return {"status": "ok", "n_frames_checked": n_req, "hands": hands_info}


def inspect_clip_hand_completeness(
    clip_dir: str | Path,
    *,
    load_source_annotation: bool = True,
) -> dict[str, Any]:
    """Audit exported clip integrity and source-annotation hand completeness.

    Returns ``status`` in ``{'ok', 'needs_review', 'invalid'}``:
    - ``'invalid'``: missing/symlinked/corrupt clip metadata or non-finite exported trajectories.
    - ``'needs_review'``: single-hand export whose source recording has finite frames for the
      unexported hand, or whose source annotation/frame alignment cannot be verified.
    - ``'ok'``: trajectories finite and all source-recorded hands accounted for.
    """
    clip_p = Path(clip_dir).resolve()
    prov = extract_clip_source_provenance(clip_p)
    issues: list[str] = []

    if prov.get("clip_json_error"):
        return {
            "status": "invalid",
            "clip_dir": str(clip_p),
            "provenance": prov,
            "issues": [f"invalid_clip_json:{prov['clip_json_error']}"],
            "review_reasons": [],
            "exported_hands": [],
            "unexported_source_hands": [],
            "source_hand_evidence": None,
        }
    if not prov["has_clip_json"]:
        return {
            "status": "invalid",
            "clip_dir": str(clip_p),
            "provenance": prov,
            "issues": ["missing_clip_json"],
            "review_reasons": [],
            "exported_hands": [],
            "unexported_source_hands": [],
            "source_hand_evidence": None,
        }

    exported_hands = sorted(set(prov["hands"]))
    if not exported_hands:
        issues.append("no_exported_hands")

    traj_p = clip_p / "trajectory.npz"
    traj_summary: dict[str, Any] = {"exists": traj_p.is_file()}
    traj_mocap_frames: list[int] = []
    if not traj_p.is_file() or traj_p.is_symlink():
        issues.append("missing_trajectory_npz")
    else:
        try:
            with np.load(traj_p, allow_pickle=False) as z:
                non_finite_keys: list[str] = []
                shapes: dict[str, list[int]] = {}
                for k in z.files:
                    arr = np.asarray(z[k])
                    shapes[k] = list(arr.shape)
                    if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
                        non_finite_keys.append(k)
                if "source_mocap_frame" in z.files:
                    smf = np.asarray(z["source_mocap_frame"]).reshape(-1)
                    if smf.size > 0 and np.all(np.isfinite(smf)):
                        traj_mocap_frames = [int(x) for x in smf.tolist()]
                traj_summary["keys"] = sorted(z.files)
                traj_summary["shapes"] = shapes
                traj_summary["non_finite_keys"] = non_finite_keys
                if non_finite_keys:
                    issues.append(f"non_finite_trajectory_arrays:{non_finite_keys}")
        except Exception as exc:
            issues.append(f"unreadable_trajectory_npz:{type(exc).__name__}:{exc}")

    fr = prov.get("frame_range")
    if isinstance(fr, list) and len(fr) == 2:
        if int(fr[1]) <= int(fr[0]):
            issues.append(f"non_positive_frame_range:{fr}")

    if issues:
        return {
            "status": "invalid",
            "clip_dir": str(clip_p),
            "provenance": prov,
            "issues": issues,
            "review_reasons": [],
            "exported_hands": exported_hands,
            "unexported_source_hands": [],
            "trajectory_summary": traj_summary,
            "source_hand_evidence": None,
        }

    unexported_source_hands: list[str] = []
    source_hand_evidence: dict[str, Any] | None = None
    review_reasons: list[str] = []

    if (
        load_source_annotation
        and len(exported_hands) < 2
        and (prov.get("source_dataset") or "").lower() == "oakink2"
        and prov.get("source_path")
    ):
        pkl_p = Path(str(prov["source_path"]))
        if pkl_p.is_file():
            doc = json.loads((clip_p / "clip.json").read_text(encoding="utf-8"))
            src = doc.get("source") if isinstance(doc.get("source"), Mapping) else {}
            rgb_fids = src.get("rgb_frame_ids")
            if isinstance(rgb_fids, list) and rgb_fids:
                frame_ids = [int(x) for x in rgb_fids]
            elif traj_mocap_frames:
                frame_ids = traj_mocap_frames
            elif isinstance(prov.get("mocap_frame_range"), list) and len(prov["mocap_frame_range"]) == 2:
                # Derive stride strictly from declared subsample_stride or source_fps/fps (zero arbitrary fallback!)
                stride = prov.get("subsample_stride")
                if stride is None and prov.get("source_fps") and prov.get("fps") and float(prov["fps"]) > 0:
                    ratio = round(float(prov["source_fps"]) / float(prov["fps"]))
                    stride = ratio if ratio >= 1 else None
                if stride is not None:
                    # mocap_frame_range is half-open [first_fid, last_fid + 1) per real_rgb_bridge.py
                    m0, m1 = int(prov["mocap_frame_range"][0]), int(prov["mocap_frame_range"][1])
                    frame_ids = list(range(m0, m1, int(stride)))
                else:
                    frame_ids = []
                    review_reasons.append("missing_frame_ids_and_stride_metadata")
            else:
                frame_ids = []
                review_reasons.append("missing_rgb_or_mocap_frame_range")

            obj_id_map = src.get("object_id_map") if isinstance(src.get("object_id_map"), Mapping) else {}
            raw_obj_ids = [str(v) for v in obj_id_map.values()]
            if frame_ids:
                source_hand_evidence = _extract_oakink2_source_hand_evidence(pkl_p, frame_ids, raw_obj_ids)
                if source_hand_evidence.get("status") != "ok":
                    review_reasons.append(
                        f"unreadable_source_annotation:{source_hand_evidence.get('status')}:{source_hand_evidence.get('error')}"
                    )
                else:
                    h_ev = source_hand_evidence.get("hands") if isinstance(source_hand_evidence, Mapping) else {}
                    for side in ("left", "right"):
                        if side in exported_hands:
                            continue
                        se = h_ev.get(side) if isinstance(h_ev, Mapping) else None
                        if isinstance(se, Mapping) and (
                            int(se.get("valid_mano_frames") or 0) > 0 or int(se.get("valid_smplx_frames") or 0) > 0
                        ):
                            unexported_source_hands.append(side)
                            review_reasons.append(
                                f"unexported_source_hand:{side}(mano_frac={se.get('valid_mano_fraction')},"
                                f"smplx_frac={se.get('valid_smplx_fraction')},"
                                f"min_obj_dist_m={se.get('min_wrist_to_object_origin_m')})"
                            )
        else:
            review_reasons.append(f"single_hand_export_source_annotation_unavailable:{pkl_p}")

    status = "needs_review" if (unexported_source_hands or review_reasons) else "ok"
    return {
        "status": status,
        "clip_dir": str(clip_p),
        "provenance": prov,
        "issues": issues,
        "review_reasons": review_reasons,
        "exported_hands": exported_hands,
        "unexported_source_hands": unexported_source_hands,
        "trajectory_summary": traj_summary,
        "source_hand_evidence": source_hand_evidence,
    }


__all__ = [
    "canonical_obj_mesh_sha256",
    "check_cross_split_source_isolation",
    "extract_clip_mesh_digests",
    "extract_clip_source_provenance",
    "inspect_clip_hand_completeness",
]
