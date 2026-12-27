#!/usr/bin/env python3
"""Isolated GPU subprocess worker for Stage C 3D object asset generation (Hunyuan3D-2.1 / TRELLIS.2).

Supports both single-object mode (``--image`` + ``--out-obj``) and single-load multi-object
batch mode (``--batch-json``) so the 6.9 GB generator checkpoint is loaded ONCE per clip.
Applies topology-preserving quadric mesh decimation (``--max-faces``, default 10000) so
generated meshes keep sub-millimeter geometry fidelity without causing 300k-face bottlenecks
in CoACD, FoundationPose, or MuJoCo physics probing.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from PIL import Image


def _keep_largest_component_and_repair(mesh):
    """Drop floating marching-cubes dust, merge duplicate vertices, fill tiny holes, and fix winding."""
    import trimesh

    m = mesh
    if m is None or len(getattr(m, "vertices", ())) == 0 or len(getattr(m, "faces", ())) == 0:
        return m
    try:
        comps = m.split(only_watertight=False)
        if len(comps) > 1:
            m = max(comps, key=lambda c: len(c.faces))
    except (ValueError, RuntimeError):
        pass
    try:
        m.merge_vertices()
        m.update_faces(m.nondegenerate_faces())
        m.update_faces(m.unique_faces())
        m.remove_unreferenced_vertices()
        if len(m.vertices) >= 4 and len(m.faces) >= 4:
            if not m.is_watertight:
                trimesh.repair.fill_holes(m)
            trimesh.repair.fix_normals(m)
    except (ValueError, RuntimeError, AttributeError):
        pass
    return m


def _decimate_mesh_if_needed(mesh, max_faces: int):
    """Reduce over-tessellated marching-cubes meshes cleanly while preserving single-component watertight manifold."""
    base = _keep_largest_component_and_repair(mesh)
    if base is None or len(getattr(base, "vertices", ())) < 4 or len(getattr(base, "faces", ())) < 4:
        return base
    raw_wt = bool(getattr(base, "is_watertight", False))
    if max_faces <= 0 or len(base.faces) <= int(max_faces):
        return base
    if hasattr(base, "simplify_quadric_decimation"):
        targets = [int(max_faces)]
        if raw_wt and len(base.faces) > int(max_faces) * 2:
            targets.append(int(max_faces) * 2)
        best = None
        for tgt in targets:
            try:
                dec = base.simplify_quadric_decimation(face_count=tgt)
                if dec is not None and len(dec.faces) >= 4 and len(dec.vertices) >= 4:
                    cleaned = _keep_largest_component_and_repair(dec)
                    if best is None:
                        best = cleaned
                    if not raw_wt or bool(getattr(cleaned, "is_watertight", False)):
                        return cleaned
            except (ImportError, ValueError, RuntimeError, TypeError):
                continue
        # Never downgrade a watertight input mesh to a non-watertight decimation result
        if best is not None and (not raw_wt or bool(getattr(best, "is_watertight", False))):
            return best
    return base


def _load_hunyuan3d21_pipeline(hy3d_src: Path):
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    shape_dir = hy3d_src / "hy3dshape"
    if shape_dir.is_dir() and str(shape_dir) not in sys.path:
        sys.path.insert(0, str(shape_dir))
    if hy3d_src.is_dir() and str(hy3d_src) not in sys.path:
        sys.path.insert(0, str(hy3d_src))
    from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline

    return Hunyuan3DDiTFlowMatchingPipeline.from_pretrained("tencent/Hunyuan3D-2.1")


def _load_trellis2_pipeline(trellis_src: Path):
    if trellis_src.is_dir() and str(trellis_src) not in sys.path:
        sys.path.insert(0, str(trellis_src))
    from trellis2.pipelines import Trellis2ImageTo3DPipeline

    pipe = Trellis2ImageTo3DPipeline.from_pretrained("microsoft/TRELLIS.2-4B")
    pipe.cuda()
    return pipe


def _generate_one(pipe, backend: str, image_path: Path, out_obj: Path, *, steps: int, octree_resolution: int, max_faces: int) -> dict:
    import numpy as np

    t_item = time.monotonic()
    img = Image.open(image_path).convert("RGBA")
    if backend == "trellis2":
        raw_mesh = pipe.run(img)[0]
    else:
        raw_mesh = pipe(image=img, num_inference_steps=int(steps), octree_resolution=int(octree_resolution))[0]
    raw_faces = int(len(raw_mesh.faces))
    mesh = _decimate_mesh_if_needed(raw_mesh, max_faces=max_faces)
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    if len(verts) < 4 or len(mesh.faces) < 4 or not bool(np.all(np.isfinite(verts))):
        raise ValueError(
            f"Generated mesh for {image_path.name} is degenerate/non-finite "
            f"(verts={len(verts)}, faces={len(mesh.faces)})"
        )
    if float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0))) <= 1e-6:
        raise ValueError(f"Generated mesh for {image_path.name} has zero spatial extent")
    out_obj.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(out_obj))
    return {
        "backend": backend,
        "image": str(image_path),
        "out_obj": str(out_obj),
        "raw_faces": raw_faces,
        "vertices": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
        "watertight": bool(getattr(mesh, "is_watertight", False)),
        "elapsed_s": round(time.monotonic() - t_item, 3),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=None, help="Input RGBA object cutout PNG (single-object mode).")
    ap.add_argument("--out-obj", default=None, help="Destination OBJ mesh path (single-object mode).")
    ap.add_argument("--batch-json", default=None, help="JSON list of {image, out_obj} items (single-load batch mode).")
    ap.add_argument("--backend", default="hunyuan3d21", choices=("hunyuan3d21", "trellis2"))
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--octree-resolution", type=int, default=256)
    ap.add_argument("--max-faces", type=int, default=10000)
    ap.add_argument("--hy3d-src", default=os.environ.get("HY3D21_SRC", ""))
    ap.add_argument("--trellis-src", default=os.environ.get("TRELLIS2_SRC", ""))
    args = ap.parse_args()

    t0 = time.monotonic()
    items: list[tuple[Path, Path]] = []
    if args.batch_json:
        raw_items = json.loads(Path(args.batch_json).read_text(encoding="utf-8"))
        for row in raw_items:
            items.append((Path(row["image"]).resolve(), Path(row["out_obj"]).resolve()))
    elif args.image and args.out_obj:
        items.append((Path(args.image).resolve(), Path(args.out_obj).resolve()))
    else:
        raise SystemExit("Provide either --batch-json or both --image and --out-obj")

    if not items:
        print(json.dumps({"backend": args.backend, "items": [], "elapsed_s": 0.0}))
        return 0

    pipe = (
        _load_trellis2_pipeline(Path(args.trellis_src))
        if args.backend == "trellis2"
        else _load_hunyuan3d21_pipeline(Path(args.hy3d_src))
    )
    results = [
        _generate_one(
            pipe,
            args.backend,
            img_p,
            out_p,
            steps=args.steps,
            octree_resolution=args.octree_resolution,
            max_faces=args.max_faces,
        )
        for img_p, out_p in items
    ]
    if args.batch_json:
        print(json.dumps({"backend": args.backend, "items": results, "elapsed_s": round(time.monotonic() - t0, 3)}))
    else:
        res0 = dict(results[0])
        res0["total_elapsed_s"] = round(time.monotonic() - t0, 3)
        print(json.dumps(res0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
