#!/usr/bin/env python3
"""Run SAM3D's texture exporter with its installed gsplat CUDA renderer."""

import argparse
import gc
import json
from pathlib import Path
import random
import runpy
import sys
from unittest.mock import patch


def _make_gsplat_render_multiview():
    from sam3d_objects.model.backbone.tdfy_dit.utils import postprocessing_utils, render_utils

    def render_multiview(sample, resolution=512, nviews=30):
        cameras = [render_utils.sphere_hammersley_sequence(i, nviews) for i in range(nviews)]
        yaws, pitches = zip(*cameras)
        extrinsics, intrinsics = render_utils.yaw_pitch_r_fov_to_extrinsics_intrinsics(
            list(yaws), list(pitches), 2, 40)
        frames = render_utils.render_frames(
            sample, extrinsics, intrinsics,
            {'resolution': resolution, 'bg_color': (0, 0, 0), 'backend': 'gsplat'})
        return frames['color'], extrinsics, intrinsics

    return postprocessing_utils, render_multiview


def _reset_rng(seed, torch_mod=None):
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    if torch_mod is not None:
        torch_mod.manual_seed(seed)
        if torch_mod.cuda.is_available():
            torch_mod.cuda.manual_seed_all(seed)


def main(exporter, arguments):
    exporter = Path(exporter).resolve(strict=True)
    if str(exporter.parent) not in sys.path:
        sys.path.insert(0, str(exporter.parent))
    sys.argv[:] = [str(exporter), *arguments]
    module = runpy.run_path(str(exporter), run_name='sam3d_mesh_export')
    postprocessing_utils, render_multiview = _make_gsplat_render_multiview()
    with patch.object(postprocessing_utils, 'render_multiview', render_multiview):
        module['main']()


def run_batch(manifest_path):
    """Load the SAM3D Inference pipeline once and reconstruct every object in the manifest."""
    manifest = json.loads(Path(manifest_path).read_text())
    items = manifest.get('items', [])
    if not isinstance(items, list):
        raise ValueError('SAM3D batch manifest requires an items list')
    if not items:
        return
    exporter = Path(manifest['exporter']).resolve(strict=True)
    config = str(manifest['config'])
    if str(exporter.parent) not in sys.path:
        sys.path.insert(0, str(exporter.parent))
    module = runpy.run_path(str(exporter), run_name='sam3d_mesh_export')
    postprocessing_utils, render_multiview = _make_gsplat_render_multiview()
    torch_mod = module.get('torch')
    omega_conf = module.get('OmegaConf')
    with patch.object(postprocessing_utils, 'render_multiview', render_multiview):
        print(f'[SAM3D-batch] Loading SAM 3D Objects pipeline once from: {config}', flush=True)
        inference = module['Inference'](config, compile=False)
        cfg = omega_conf.load(str(Path(config))) if omega_conf is not None else None
        process_one = module['_process_one']
        for idx, item in enumerate(items):
            name = str(item.get('name', f'item_{idx}'))
            seed = int(item.get('seed', 42))
            print(f'=== [SAM3D_BATCH_ITEM_START] {name} ===', flush=True)
            _reset_rng(seed, torch_mod)
            process_one(
                str(item['image_path']),
                str(item['masks_dir']),
                inference=inference,
                depth_model=None,
                cfg=cfg,
                seed=seed,
                with_mesh_postprocess=bool(item.get('with_mesh_postprocess', True)),
                with_texture_baking=bool(item.get('with_texture_baking', True)),
                use_vertex_color=bool(item.get('use_vertex_color', False)),
                force_layout_post_optimization=bool(item.get('force_layout_post_optimization', False)),
                disable_shape_icp=bool(item.get('disable_shape_icp', False)),
            )
            gc.collect()
            if torch_mod is not None and torch_mod.cuda.is_available():
                torch_mod.cuda.empty_cache()
            print(f'=== [SAM3D_BATCH_ITEM_END] {name} ===', flush=True)


def _cli(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == '--batch-manifest':
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--batch-manifest', required=True, type=Path)
        parsed = parser.parse_args(args)
        run_batch(parsed.batch_manifest)
        return
    if not args:
        raise SystemExit('usage: sam3d_texture.py (<exporter> <args...> | --batch-manifest <manifest.json>)')
    main(args[0], args[1:])


if __name__ == '__main__':
    _cli()
