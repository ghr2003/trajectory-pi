"""Stage-B VLM-driven best-frame selection & deterministic offline fallback (SSOT).

Replaces ad-hoc 3D world-AABB heuristics with a clean, modular, zero-magic-constant pipeline:
  1. ``select_fallback_best_frame``: Pure geometric deterministic fallback (~18 lines, 0 arbitrary
     constants) used offline or when VLM is disabled/unavailable/faulty — prefers non-border
     frames and suppresses single-frame SAM3 bleed spikes via 3-frame local median clamping.
  2. ``sample_candidate_frames``: Uniformly samples up to ``max_candidates`` valid frames per
     entity (or articulated part), always pinning ``valid[0]``, ``valid[-1]``, and ``fallback_f``
     so opening, closing, and resting configurations are always visible.
  3. ``build_object_contact_sheets``: Renders one compact paired contact sheet JPEG per target
     (left: RGB + context with cyan SAM3 mask contour; right: checkerboard RGBA cutout) with
     strictly objective per-frame metadata, plus writes ``FRAME_SELECTOR_MANIFEST.json``.
  4. ``select_best_frames_with_vlm``: Single batched multimodal VLM call across all targets via
     ``verifier/llm_bridge_client.py:invoke_vlm_request`` (local Codex subscription or OpenAI API),
     strictly fail-closed to ``fallback_frame_idx`` on any error or out-of-candidate hallucination.
  5. ``apply_best_frame_overrides``: Single authoritative applier shared by inline Stage-B VLM
     and remote ``--resume-from-stage-c --best-frames-json`` — validates masks on disk, re-exports
     affected RGBA cutouts atomically, updates ``best_frame_idx``/``bbox_xyxy``/``notes``, and
     atomically rewrites ``OBJECT_DISCOVERY.json``.
"""
from __future__ import annotations

import json
import math
from pathlib import Path, PurePosixPath
import re
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from pass1.intake.policy import DEFAULT_RECON_POLICY, ReconPolicyConfig
from pass1.recon.blender_mesh_editor import (
    BlenderMeshEditError,
    BlenderScriptSecurityError,
    audit_blender_script_ast,
)
from pass1.recon.contracts import DiscoveredObject, ObjectDiscoveryArtifact, VALID_GEOMETRY_ROUTES
from pass1.recon.scene_geometry import compute_observed_cloud_pca_extents
from verifier.llm_bridge_client import (
    check_vlm_availability,
    extract_json_object,
    invoke_vlm_request,
)
from verifier.provider_auth import DEFAULT_PROVIDER, normalize_provider, resolve_codex_credential_path

FRAME_SELECTOR_MANIFEST_SCHEMA = "pass1.recon.frame_selector_manifest.v1"
FRAME_SELECTOR_RESULT_SCHEMA = "pass1.recon.frame_selector_result.v1"
VALID_OCCLUSION_LEVELS: frozenset[str] = frozenset({"none", "partial", "severe"})
_UNSET: Any = object()

# Pure visual layout dimensions for contact sheet rendering (not physical thresholds).
_SHEET_TILE_PX = 256
_SHEET_LABEL_H = 32
_SHEET_GAP_PX = 8
_SHEET_COLS = 2
_CONTEXT_PAD_RATIO = 0.25
_CONTEXT_MIN_PAD_PX = 16
_CUTOUT_PAD_PX = 16
_VALID_SHEET_EXTS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".webp"})

FRAME_SELECTOR_SYSTEM_PROMPT = """\
You are a robotics perception & 3D geometry engineer choosing the single best reference frame AND the optimal 3D reconstruction route per target BEFORE 3D asset building and 6-DoF pose tracking.

Attached images:
- If a global workspace overview image (`scene_context_f0.jpg`) is attached FIRST, use it to judge true cross-object scale ratios, resting contacts, and symmetric shapes behind minor occlusion.
- Each subsequent contact sheet corresponds in exact order to ONE target (`target_key`). Each cell displays:
  - Top bar: objective frame stats `f=<frame_idx> | <area_pct>% | d=<valid_depth_pct>% | OK or BORDER`.
  - Left panel: RGB context crop around the target with the SAM3 mask boundary drawn in cyan.
  - Right panel: the exact RGBA cutout on a checkerboard background.

Part 1 — Reference frame selection (`frame_idx`, `occlusion_level`):
1. **Unoccluded & uncropped completeness first**: Strongly prefer frames where the target is fully visible and NOT occluded by hands/fingers, another foreground object, or cropped by the image border (`OK` over `BORDER`). A target resting cleanly on the table or support surface with zero hand occlusion is IDEAL.
2. **Clean segmentation mask**: Reject cutouts on the right panel that bleed onto background walls/tables/hands or collapse into partial fragments.
3. **Clear 3D geometry & articulated visibility**: For objects with moving parts or open interior cavities, prefer an unoccluded frame that clearly exposes its 3D structure.
4. **Honest occlusion reporting**: `"none"` (cleanly visible), `"partial"` (minor finger/edge occlusion), or `"severe"` (all candidates heavily occluded/clipped).

Part 2 — Topology-aware 3D reconstruction route (`geometry_route`, `bpy_script`) for `kind="object"` targets ONLY:
Choose strictly by **pure 3D geometric topology** (never guess from object labels alone):
- `"parametric_blender"`: Choose when the object's primary geometry can be constructed accurately with clean parametric CAD-like solids — e.g., flat boards/slabs, rectangular or rounded boxes/shells, hollow open-top containers/trays/plates/bowls, rings/tubes/cylinders/surfaces of revolution, or regular hinged/sliding rigid housings — where flat resting bottoms, true open cavities, and crisp symmetry are critical for MuJoCo physics and 6-DoF tracking.
  - When choosing `"parametric_blender"`, write a clean, self-contained headless Blender 4.5 script in `bpy_script` defining `def edit_mesh(obj):` that constructs the complete mesh centered at `(0, 0, 0)`, aligned cleanly to principal axes (flat bottom resting plane normal along `-Z`, longest extent along `X`, second along `Y`, height/thickness along `Z`), strictly watertight 2-manifold (`<= 8000` triangles), outward normals via `bmesh.ops.recalc_face_normals(bm, faces=bm.faces)`, `bm.to_mesh(obj.data)`, `bm.free()`, `obj.data.update()`.
  - Size the mesh in exact metric metres combining BOTH the selected frame's `obs_3d_pca_m` (`[major, mid, minor]`) AND the real visual aspect ratios seen in the RGB cutout & scene overview (remember: single-view depth PCA often overestimates the minor thickness of thin flat slabs/lids/boards — trust visual thickness proportion relative to the reliable major/mid span!).
  - STRICT AST SANDBOX for `bpy_script`: Allowed imports ONLY `bpy`, `bmesh`, `math`, `mathutils`, `numpy`. NO `os`, `sys`, `open`, `bpy.ops.wm`, `getattr`, dunders, or numpy file I/O. Use explicit for-loops or list comprehensions (`[v.co.z for v in bm.verts]`); NO generator expressions (`min(v.co.z for ...)`), `yield`, `async`, or `match/case`.
- `"neural_3d"`: Choose when the object has organic freeform curves, irregular asymmetric contours, sculpted/wrinkled surfaces, curved handles, or complex multi-part tool silhouettes where parametric primitives would lose visual silhouette fidelity for 6-DoF tracking (set `"bpy_script": null`).
- For `kind="part"` targets (`<oid>::<part>`), ALWAYS output `"geometry_route": "neural_3d"` and `"bpy_script": null`.

Return ONLY one valid JSON object matching this exact schema (every `frame_idx` MUST come verbatim from that target's listed `candidate_frames`):
{
  "selections": {
    "<target_key>": {
      "frame_idx": <int>,
      "occlusion_level": "none" | "partial" | "severe",
      "geometry_route": "parametric_blender" | "neural_3d",
      "bpy_script": null | "<python source defining def edit_mesh(obj):>",
      "reason": "<1-2 concise sentences citing visual evidence and geometric topology>"
    }
  }
}
"""


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)
    return path


def _load_ui_font(size: int = 15) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    try:
        return ImageFont.load_default(size=int(size))
    except TypeError:
        return ImageFont.load_default()


def _assert_within_dir(target: Path, base_dir: Path, *, label: str) -> Path:
    resolved_base = base_dir.resolve()
    resolved_target = target.resolve()
    try:
        resolved_target.relative_to(resolved_base)
    except ValueError as exc:
        raise ValueError(f"{label} {str(resolved_target)!r} escapes allowed directory {str(resolved_base)!r}") from exc
    if resolved_target == resolved_base:
        raise ValueError(f"{label} must be a file inside {str(resolved_base)!r}, not the directory itself")
    return resolved_target


def _safe_filename_token(raw: str) -> str:
    tok = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(raw or "").strip()).strip("_.")
    return tok[:96] or "target"


def _mask_touches_border(mask_2d: np.ndarray) -> bool:
    if mask_2d.size == 0:
        return False
    return bool(
        mask_2d[0, :].any()
        or mask_2d[-1, :].any()
        or mask_2d[:, 0].any()
        or mask_2d[:, -1].any()
    )


def export_rgba_cutout(
    frame_path: str | Path,
    mask: np.ndarray,
    out_path: str | Path,
    *,
    pad_px: int = _CUTOUT_PAD_PX,
) -> Path:
    """Atomically save tight square RGBA cutout of an object for 3D shape generation."""
    dst = Path(out_path).resolve()
    rgb = np.asarray(Image.open(frame_path).convert("RGB"), dtype=np.uint8)
    m = np.asarray(mask, dtype=bool)
    ys, xs = np.where(m)
    if len(ys) == 0:
        raise ValueError(f"Cannot export RGBA cutout from empty mask for {dst.name}")
    h, w = rgb.shape[:2]
    if m.shape != (h, w):
        raise ValueError(f"Mask shape {m.shape} != frame RGB shape {(h, w)} for {dst.name}")
    y0 = max(0, int(ys.min()) - int(pad_px))
    y1 = min(h, int(ys.max()) + int(pad_px) + 1)
    x0 = max(0, int(xs.min()) - int(pad_px))
    x1 = min(w, int(xs.max()) + int(pad_px) + 1)

    crop_rgb = rgb[y0:y1, x0:x1]
    crop_a = m[y0:y1, x0:x1].astype(np.uint8) * 255
    ch, cw = crop_rgb.shape[:2]
    side = max(ch, cw)
    canvas = np.zeros((side, side, 4), dtype=np.uint8)
    oy = (side - ch) // 2
    ox = (side - cw) // 2
    canvas[oy : oy + ch, ox : ox + cw, :3] = crop_rgb
    canvas[oy : oy + ch, ox : ox + cw, 3] = crop_a
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.stem}.tmp{dst.suffix or '.png'}")
    Image.fromarray(canvas, mode="RGBA").save(tmp)
    tmp.replace(dst)
    return dst


def select_fallback_best_frame(
    masks: np.ndarray,
    obs: np.ndarray | None = None,
) -> tuple[int, dict[str, Any]]:
    """Deterministic zero-magic-constant offline fallback frame selector.

    Rules (pure frustum geometry + 3-frame local median spike clamping):
      1. Consider non-empty frames (preferring ``obs[t] == True`` when any observed frame is non-empty).
      2. Prefer frames whose mask does NOT touch any of the 4 image borders (avoids frustum truncation).
      3. Suppress isolated single-frame SAM3 bleed spikes: for each candidate ``t``, compute local
         neighborhood baseline ``nbr_med`` over valid frames in ``{t-1, t, t+1}`` (median of 3 when
         all 3 exist; ``min`` of 2 at sequence boundaries so endpoint spikes are clamped too; own
         area when isolated), and clamp ``eff_area[t] = min(area[t], nbr_med)``.
      4. Maximize ``(eff_area[t], -abs(area[t] - nbr_med), -t)`` so clean stable frames strictly beat
         bleed-enlarged frames with zero arbitrary ratio constants.
    """
    m = np.asarray(masks, dtype=bool)
    n_frames = int(m.shape[0]) if m.ndim == 3 else 0
    if n_frames <= 0:
        return 0, {"basis": "empty_masks_fallback", "valid_count": 0}
    areas = m.reshape(n_frames, -1).sum(axis=1).astype(np.int64)
    non_empty = [t for t in range(n_frames) if int(areas[t]) > 0]
    if not non_empty:
        return 0, {"basis": "empty_masks_fallback", "valid_count": 0}

    valid = non_empty
    if obs is not None:
        obs_arr = np.asarray(obs, dtype=bool)
        if obs_arr.shape == (n_frames,):
            obs_valid = [t for t in non_empty if bool(obs_arr[t])]
            if obs_valid:
                valid = obs_valid

    non_border = [t for t in valid if not _mask_touches_border(m[t])]
    eval_pool = non_border if non_border else valid
    valid_set = set(valid)

    # Prefer frames with at least one temporally adjacent valid neighbor so isolated 1-frame
    # mask hallucinations surrounded by empty/unobserved frames cannot beat stable sequences.
    supported_pool = [
        t for t in eval_pool if ((t - 1) in valid_set or (t + 1) in valid_set)
    ]
    score_pool = supported_pool if supported_pool else eval_pool

    best_f = score_pool[0]
    best_key: tuple[float, float, int] | None = None
    best_eff = 0.0
    best_dev = 0.0
    for t in score_pool:
        nbrs = [float(areas[k]) for k in (t - 1, t, t + 1) if k in valid_set]
        if len(nbrs) >= 3:
            nbr_base = float(np.median(nbrs))
        elif len(nbrs) == 2:
            nbr_base = float(min(nbrs))
        else:
            nbr_base = float(areas[t])
        eff_area = min(float(areas[t]), nbr_base)
        dev = abs(float(areas[t]) - nbr_base)
        key = (eff_area, -dev, -int(t))
        if best_key is None or key > best_key:
            best_key = key
            best_f = int(t)
            best_eff = eff_area
            best_dev = dev

    return best_f, {
        "basis": "non_border_median_clamped_area",
        "selected_f": best_f,
        "selected_area_px": int(areas[best_f]),
        "selected_eff_area_px": round(best_eff, 1),
        "selected_spike_dev_px": round(best_dev, 1),
        "used_non_border_pool": bool(non_border),
        "used_temporal_support_pool": bool(supported_pool),
        "valid_count": len(valid),
    }


def sample_candidate_frames(
    masks: np.ndarray,
    obs: np.ndarray | None = None,
    *,
    max_candidates: int = 8,
) -> tuple[list[int], int, dict[str, Any]]:
    """Sample up to ``max_candidates`` valid frame indices for VLM visual inspection.

    Always pins ``valid[0]``, ``valid[-1]``, and ``fallback_f`` (within ``max_candidates``) so
    opening, closing, and unoccluded resting states are always represented, then fills remaining
    slots uniformly across the valid frame range.
    """
    cap = max(1, int(max_candidates))
    m = np.asarray(masks, dtype=bool)
    n_frames = int(m.shape[0]) if m.ndim == 3 else 0
    fallback_f, fallback_meta = select_fallback_best_frame(m, obs)
    if n_frames <= 0:
        return [], 0, fallback_meta
    areas = m.reshape(n_frames, -1).sum(axis=1)
    valid = [t for t in range(n_frames) if int(areas[t]) > 0]
    if not valid:
        return [], 0, fallback_meta

    if len(valid) <= cap:
        return valid, fallback_f, fallback_meta

    # Priority anchors: deterministic fallback first, then sequence endpoints (opening vs closing coverage).
    anchor_order: list[int] = []
    for f in (fallback_f, valid[0], valid[-1]):
        if f in valid and f not in anchor_order:
            anchor_order.append(f)

    if cap <= len(anchor_order):
        return sorted(anchor_order[:cap]), fallback_f, fallback_meta

    # Fill remaining slots by greedily bisecting the largest index gap in `valid` so both
    # left and right sides around `fallback_f` are balanced evenly without tail skew.
    pos_by_frame = {f: idx for idx, f in enumerate(valid)}
    selected_pos: list[int] = sorted(pos_by_frame[f] for f in anchor_order)
    while len(selected_pos) < cap:
        best_gap = -1
        best_mid = -1
        for i in range(len(selected_pos) - 1):
            lo_p = selected_pos[i]
            hi_p = selected_pos[i + 1]
            gap = hi_p - lo_p
            if gap > 1 and gap > best_gap:
                best_gap = gap
                best_mid = (lo_p + hi_p) // 2
        if best_mid < 0:
            break
        selected_pos.append(best_mid)
        selected_pos.sort()

    return [valid[p] for p in selected_pos[:cap]], fallback_f, fallback_meta


def _make_checkerboard(h: int, w: int, cell: int = 12) -> np.ndarray:
    yy, xx = np.indices((h, w))
    chk = ((yy // cell) + (xx // cell)) % 2
    out = np.empty((h, w, 3), dtype=np.uint8)
    out[chk == 0] = (210, 210, 210)
    out[chk == 1] = (165, 165, 165)
    return out


def _fit_square_rgb(img_rgb: np.ndarray, size: int, bg_rgb: tuple[int, int, int] = (32, 32, 32)) -> np.ndarray:
    h, w = img_rgb.shape[:2]
    if h <= 0 or w <= 0:
        return np.full((size, size, 3), bg_rgb, dtype=np.uint8)
    scale = min(float(size) / float(w), float(size) / float(h))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = np.asarray(
        Image.fromarray(img_rgb, mode="RGB").resize((nw, nh), Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )
    canvas = np.full((size, size, 3), bg_rgb, dtype=np.uint8)
    oy = (size - nh) // 2
    ox = (size - nw) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized
    return canvas


def _mask_outline_pixels(mask_2d: np.ndarray) -> np.ndarray:
    """Compute a 1-2 px inner/outer contour without OpenCV dependency."""
    m = np.asarray(mask_2d, dtype=bool)
    if m.ndim != 2 or m.size == 0:
        return np.zeros_like(m, dtype=bool)
    padded = np.pad(m, 1, mode="constant", constant_values=False)
    eroded = (
        padded[1:-1, 1:-1]
        & padded[:-2, 1:-1]
        & padded[2:, 1:-1]
        & padded[1:-1, :-2]
        & padded[1:-1, 2:]
    )
    return m & (~eroded)


def _render_candidate_pair_tile(
    rgb: np.ndarray,
    mask_2d: np.ndarray,
    label: str,
    *,
    tile_px: int = _SHEET_TILE_PX,
    label_h: int = _SHEET_LABEL_H,
) -> Image.Image:
    h, w = rgb.shape[:2]
    ys, xs = np.where(mask_2d)
    if len(ys) == 0:
        blank = Image.new("RGB", (tile_px * 2, tile_px + label_h), (40, 40, 40))
        draw = ImageDraw.Draw(blank)
        draw.text((6, 6), label, fill=(255, 220, 120))
        return blank

    bw = int(xs.max()) - int(xs.min()) + 1
    bh = int(ys.max()) - int(ys.min()) + 1
    ctx_pad = max(_CONTEXT_MIN_PAD_PX, int(round(_CONTEXT_PAD_RATIO * max(bw, bh))))
    cy0 = max(0, int(ys.min()) - ctx_pad)
    cy1 = min(h, int(ys.max()) + ctx_pad + 1)
    cx0 = max(0, int(xs.min()) - ctx_pad)
    cx1 = min(w, int(xs.max()) + ctx_pad + 1)

    ctx_rgb = rgb[cy0:cy1, cx0:cx1].copy()
    ctx_mask = mask_2d[cy0:cy1, cx0:cx1]
    outline = _mask_outline_pixels(ctx_mask)
    # Thicken outline by 1px for crisp readability after downscaling
    if outline.any():
        p = np.pad(outline, 1, mode="constant", constant_values=False)
        outline_thick = outline | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
        ctx_rgb[outline_thick] = (0, 235, 255)
    left_tile = _fit_square_rgb(ctx_rgb, tile_px, bg_rgb=(28, 28, 28))

    # Right tile: exact RGBA cutout composited on checkerboard so bleed/missing regions pop out visually
    cut_pad = _CUTOUT_PAD_PX
    ky0 = max(0, int(ys.min()) - cut_pad)
    ky1 = min(h, int(ys.max()) + cut_pad + 1)
    kx0 = max(0, int(xs.min()) - cut_pad)
    kx1 = min(w, int(xs.max()) + cut_pad + 1)
    cut_rgb = rgb[ky0:ky1, kx0:kx1]
    cut_m = mask_2d[ky0:ky1, kx0:kx1]
    ch, cw = cut_rgb.shape[:2]
    side = max(ch, cw)
    sq_rgb = np.zeros((side, side, 3), dtype=np.uint8)
    sq_m = np.zeros((side, side), dtype=bool)
    oy = (side - ch) // 2
    ox = (side - cw) // 2
    sq_rgb[oy : oy + ch, ox : ox + cw] = cut_rgb
    sq_m[oy : oy + ch, ox : ox + cw] = cut_m
    sq_rgb_rs = np.asarray(
        Image.fromarray(sq_rgb, mode="RGB").resize((tile_px, tile_px), Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )
    sq_m_rs = (
        np.asarray(
            Image.fromarray(sq_m.astype(np.uint8) * 255, mode="L").resize((tile_px, tile_px), Image.Resampling.NEAREST),
            dtype=np.uint8,
        )
        > 127
    )
    right_tile = _make_checkerboard(tile_px, tile_px)
    right_tile[sq_m_rs] = sq_rgb_rs[sq_m_rs]

    cell = Image.new("RGB", (tile_px * 2, tile_px + label_h), (24, 24, 28))
    cell.paste(Image.fromarray(left_tile, mode="RGB"), (0, label_h))
    cell.paste(Image.fromarray(right_tile, mode="RGB"), (tile_px, label_h))
    draw = ImageDraw.Draw(cell)
    font = _load_ui_font(15)
    draw.rectangle([0, 0, tile_px * 2 - 1, label_h - 1], fill=(22, 26, 34))
    draw.line([(tile_px, label_h), (tile_px, tile_px + label_h - 1)], fill=(90, 90, 100), width=1)
    draw.text((8, 7), label, fill=(240, 244, 248), font=font)
    return cell


def _render_contact_sheet_image(
    *,
    target_key: str,
    description: str,
    candidate_frames: Sequence[int],
    frame_paths: Sequence[Path],
    masks: np.ndarray,
    per_frame_stats: Mapping[int, Mapping[str, Any]],
    out_path: Path,
) -> Path:
    header_h = 36
    cell_w = _SHEET_TILE_PX * 2
    cell_h = _SHEET_TILE_PX + _SHEET_LABEL_H
    n = max(1, len(candidate_frames))
    cols = min(_SHEET_COLS, n)
    rows = (n + cols - 1) // cols
    sheet_w = cols * cell_w + (cols + 1) * _SHEET_GAP_PX
    sheet_h = header_h + rows * cell_h + (rows + 1) * _SHEET_GAP_PX

    canvas = Image.new("RGB", (sheet_w, sheet_h), (14, 16, 20))
    draw = ImageDraw.Draw(canvas)
    title_font = _load_ui_font(16)
    title = f"target={target_key} | desc={description[:60]} | left=RGB+mask right=cutout"
    draw.text((_SHEET_GAP_PX, 9), title, fill=(255, 255, 255), font=title_font)

    for idx, f_idx in enumerate(candidate_frames):
        rgb = np.asarray(Image.open(frame_paths[f_idx]).convert("RGB"), dtype=np.uint8)
        st = per_frame_stats[f_idx]
        border_tag = "BORDER" if st["touches_border"] else "OK"
        if st.get("valid_depth_pct") is not None:
            lbl = f"f={f_idx} | {st['area_pct']:.1f}% | d={st['valid_depth_pct']:.0f}% | {border_tag}"
        else:
            lbl = f"f={f_idx} | {st['area_pct']:.1f}% | {border_tag}"
        tile = _render_candidate_pair_tile(rgb, masks[f_idx], lbl)
        r = idx // cols
        c = idx % cols
        x0 = _SHEET_GAP_PX + c * (cell_w + _SHEET_GAP_PX)
        y0 = header_h + _SHEET_GAP_PX + r * (cell_h + _SHEET_GAP_PX)
        canvas.paste(tile, (x0, y0))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(f".{out_path.stem}.tmp.jpg")
    canvas.save(tmp, format="JPEG", quality=90, optimize=True)
    tmp.replace(out_path)
    return out_path


def _compute_per_frame_stats(
    candidate_frames: Sequence[int],
    masks: np.ndarray,
    depth_maps: np.ndarray | None,
    policy: ReconPolicyConfig,
    *,
    K: np.ndarray | None = None,
    T_wc: np.ndarray | None = None,
    compute_pca: bool = False,
) -> dict[int, dict[str, Any]]:
    areas = masks.reshape(masks.shape[0], -1).sum(axis=1)
    max_area = max(1, int(areas.max())) if masks.shape[0] > 0 else 1
    min_d = float(policy.min_valid_depth_m)
    max_d = float(policy.max_valid_depth_m)
    out: dict[int, dict[str, Any]] = {}
    for f in candidate_frames:
        mf = masks[f]
        area = int(areas[f])
        valid_depth_pct: float | None = None
        if depth_maps is not None and f < depth_maps.shape[0] and area > 0:
            z = depth_maps[f][mf]
            ok = np.isfinite(z) & (z >= min_d) & (z <= max_d)
            valid_depth_pct = round(100.0 * float(np.sum(ok)) / float(area), 1)
        obs_pca: list[float] | None = None
        if (
            compute_pca
            and depth_maps is not None
            and K is not None
            and T_wc is not None
            and f < depth_maps.shape[0]
            and f < len(T_wc)
            and area >= 30
        ):
            obs_pca = compute_observed_cloud_pca_extents(
                depth_map=depth_maps[f],
                K=K,
                T_wc=T_wc[f],
                mask=mf,
                policy=policy,
            )
        rec_f: dict[str, Any] = {
            "area_px": area,
            "area_pct": round(100.0 * float(area) / float(max_area), 1),
            "valid_depth_pct": valid_depth_pct,
            "touches_border": _mask_touches_border(mf),
        }
        if obs_pca is not None:
            rec_f["obs_3d_pca_m"] = obs_pca
        out[int(f)] = rec_f
    return out


def build_object_contact_sheets(
    *,
    discovery: ObjectDiscoveryArtifact,
    frame_paths: Sequence[Path],
    discovery_dir: str | Path,
    depth_maps: np.ndarray | None = None,
    K: np.ndarray | None = None,
    T_wc: np.ndarray | None = None,
    policy: ReconPolicyConfig = DEFAULT_RECON_POLICY,
) -> dict[str, Any]:
    """Generate one compact contact sheet JPEG per discovered object (and part) + scene overview + manifest JSON."""
    disc_dir = Path(discovery_dir).resolve()
    fs_dir = disc_dir / "frame_selector"
    fs_dir.mkdir(parents=True, exist_ok=True)
    max_cands = max(1, int(policy.frame_selector_max_candidates))
    n_frames = len(frame_paths)

    scene_context_path: str | None = None
    if frame_paths and Path(frame_paths[0]).is_file():
        ctx_im = Image.open(frame_paths[0]).convert("RGB")
        max_side = 960
        cw, ch = ctx_im.size
        if max(cw, ch) > max_side:
            sc = float(max_side) / float(max(cw, ch))
            ctx_im = ctx_im.resize(
                (max(1, int(round(cw * sc))), max(1, int(round(ch * sc)))),
                Image.Resampling.BILINEAR,
            )
        ctx_dst = fs_dir / "scene_context_f0.jpg"
        ctx_tmp = ctx_dst.with_name(f".{ctx_dst.stem}.tmp.jpg")
        ctx_im.save(ctx_tmp, format="JPEG", quality=88, optimize=True)
        ctx_tmp.replace(ctx_dst)
        scene_context_path = str(ctx_dst)

    targets: list[dict[str, Any]] = []
    for obj in discovery.objects:
        with np.load(obj.mask_npz_path, allow_pickle=False) as mz:
            masks = np.asarray(mz["masks"], dtype=bool)
            obs = np.asarray(mz["observed_mask"], dtype=bool) if "observed_mask" in mz else None
        cands, fb_f, fb_meta = sample_candidate_frames(masks, obs, max_candidates=max_cands)
        if not cands:
            continue
        stats = _compute_per_frame_stats(cands, masks, depth_maps, policy, K=K, T_wc=T_wc, compute_pca=True)
        sheet_p = fs_dir / f"sheet_{len(targets):02d}_obj_{_safe_filename_token(obj.entity_id)}.jpg"
        _render_contact_sheet_image(
            target_key=obj.entity_id,
            description=obj.description,
            candidate_frames=cands,
            frame_paths=frame_paths,
            masks=masks,
            per_frame_stats=stats,
            out_path=sheet_p,
        )
        targets.append(
            {
                "target_key": obj.entity_id,
                "kind": "object",
                "entity_id": obj.entity_id,
                "part_name": None,
                "description": obj.description,
                "kinematic_type": obj.kinematic_type,
                "candidate_frames": [int(f) for f in cands],
                "fallback_frame_idx": int(fb_f),
                "fallback_meta": fb_meta,
                "sheet_path": str(sheet_p),
                "per_frame_stats": {str(k): v for k, v in stats.items()},
            }
        )

        # Unify articulated part cutouts under the exact same selector contract.
        for pname, pm_path in (obj.part_mask_npz_paths or {}).items():
            pm_p = Path(pm_path)
            if not pm_p.is_file():
                continue
            with np.load(pm_p, allow_pickle=False) as pmz:
                pmasks = np.asarray(pmz["masks"], dtype=bool)
                pobs = np.asarray(pmz["observed_mask"], dtype=bool) if "observed_mask" in pmz else None
            pcands, pfb_f, pfb_meta = sample_candidate_frames(pmasks, pobs, max_candidates=max_cands)
            if not pcands:
                continue
            pstats = _compute_per_frame_stats(pcands, pmasks, depth_maps, policy, compute_pca=False)
            tkey = f"{obj.entity_id}::{pname}"
            psheet = (
                fs_dir
                / f"sheet_{len(targets):02d}_part_{_safe_filename_token(obj.entity_id)}__{_safe_filename_token(pname)}.jpg"
            )
            _render_contact_sheet_image(
                target_key=tkey,
                description=f"{obj.description} / part={pname}",
                candidate_frames=pcands,
                frame_paths=frame_paths,
                masks=pmasks,
                per_frame_stats=pstats,
                out_path=psheet,
            )
            targets.append(
                {
                    "target_key": tkey,
                    "kind": "part",
                    "entity_id": obj.entity_id,
                    "part_name": str(pname),
                    "description": f"{obj.description} (part: {pname})",
                    "kinematic_type": obj.kinematic_type,
                    "candidate_frames": [int(f) for f in pcands],
                    "fallback_frame_idx": int(pfb_f),
                    "fallback_meta": pfb_meta,
                    "sheet_path": str(psheet),
                    "per_frame_stats": {str(k): v for k, v in pstats.items()},
                }
            )

    manifest: dict[str, Any] = {
        "schema": FRAME_SELECTOR_MANIFEST_SCHEMA,
        "discovery_dir": str(disc_dir),
        "scene_context_path": scene_context_path,
        "frame_count": int(n_frames),
        "max_candidates": int(max_cands),
        "targets": targets,
    }
    _write_json_atomic(fs_dir / "FRAME_SELECTOR_MANIFEST.json", manifest)
    return manifest


def build_frame_selector_user_prompt(
    manifest: Mapping[str, Any],
    *,
    has_scene_context_image: bool = False,
) -> str:
    """Build concise structured prompt listing each target's candidate frames, objective stats, and 3D PCA extents."""
    targets = manifest.get("targets") or []
    lines: list[str] = []
    if has_scene_context_image:
        lines.append("Image 1 is the global t=0 workspace RGB overview (`scene_context_f0.jpg`).")
        lines.append(
            f"Images 2..{len(targets) + 1} correspond in exact order to the {len(targets)} target(s) below:"
        )
    else:
        lines.append(
            f"Select the single best reference frame and 3D geometry route for each of the {len(targets)} target(s) below."
        )
        lines.append("The attached images correspond in exact order to the targets listed below:")
    lines.append("")
    for idx, t in enumerate(targets, start=1):
        kind = str(t.get("kind") or "object")
        pfs = t.get("per_frame_stats") if isinstance(t.get("per_frame_stats"), Mapping) else {}
        pca_tokens: list[str] = []
        if kind == "object":
            for cf in t.get("candidate_frames") or ():
                st = pfs.get(str(cf))
                if isinstance(st, Mapping) and isinstance(st.get("obs_3d_pca_m"), list) and len(st["obs_3d_pca_m"]) == 3:
                    cm = [round(float(x) * 100.0, 1) for x in st["obs_3d_pca_m"]]
                    pca_tokens.append(f"f{cf}:{cm}cm")
        pca_str = f" | obs_3d_pca_by_frame=[{', '.join(pca_tokens)}]" if pca_tokens else ""
        lines.append(
            f"{idx}. target_key={t['target_key']!r} | kind={kind!r} | description={t.get('description', '')!r} "
            f"| kinematic_type={t.get('kinematic_type', 'rigid')!r} "
            f"| candidate_frames={t['candidate_frames']}{pca_str}"
        )
    lines.append("")
    lines.append(
        "Return ONLY one JSON object with top-level key `selections` mapping every `target_key` "
        "to `{\"frame_idx\": <int in candidate_frames>, \"occlusion_level\": \"none\"|\"partial\"|\"severe\", "
        "\"geometry_route\": \"parametric_blender\"|\"neural_3d\", \"bpy_script\": null|\"...\", \"reason\": \"...\"}`."
    )
    return "\n".join(lines)


def _fallback_selection_result(
    manifest: Mapping[str, Any],
    *,
    status: str,
    reason: str | None = None,
    usage: Mapping[str, Any] | None = None,
    wall_s: float = 0.0,
) -> dict[str, Any]:
    selections: dict[str, dict[str, Any]] = {}
    for t in manifest.get("targets") or ():
        tkey = str(t["target_key"])
        fb_f = int(t["fallback_frame_idx"])
        selections[tkey] = {
            "frame_idx": fb_f,
            "occlusion_level": "partial",
            "geometry_route": "neural_3d",
            "bpy_script": None,
            "reason": f"deterministic_fallback:{reason or status}",
            "source": "fallback_deterministic",
            "fallback_frame_idx": fb_f,
        }
    return {
        "schema": FRAME_SELECTOR_RESULT_SCHEMA,
        "status": status,
        "unavailable_reason": reason,
        "selections": selections,
        "usage": dict(usage or {}),
        "wall_s": round(float(wall_s), 3),
    }


def _parse_strict_int(val: Any) -> int | None:
    if isinstance(val, (bool, np.bool_)):
        return None
    if isinstance(val, (int, np.integer)):
        return int(val)
    return None


def _sanitize_json_value(val: Any) -> Any:
    """SSOT recursive JSON sanitizer so json.dumps(..., allow_nan=False) never fails on NaN/Inf/numpy scalars."""
    if val is None or isinstance(val, (bool, str)):
        return val
    if isinstance(val, np.bool_):
        return bool(val)
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        fv = float(val)
        return fv if math.isfinite(fv) else str(fv)
    if isinstance(val, Mapping):
        return {str(k): _sanitize_json_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_sanitize_json_value(x) for x in val]
    return repr(val)[:300]


def _json_safe_scalar(val: Any) -> Any:
    return _sanitize_json_value(val)


def select_best_frames_with_vlm(
    manifest: Mapping[str, Any],
    *,
    sheet_path_overrides: Mapping[str, str | Path] | None = None,
    scene_context_override: str | Path | None = _UNSET,
    policy: ReconPolicyConfig = DEFAULT_RECON_POLICY,
    vlm_config: Mapping[str, Any] | None = None,
    vlm_runner: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run one batched VLM call over all target contact sheets for frame selection + topology routing."""
    started = time.monotonic()
    targets = list(manifest.get("targets") or ())
    if not targets:
        return {
            "schema": FRAME_SELECTOR_RESULT_SCHEMA,
            "status": "empty_targets",
            "unavailable_reason": None,
            "selections": {},
            "usage": {},
            "wall_s": 0.0,
        }

    if not bool(policy.frame_selector_vlm_enabled):
        return _fallback_selection_result(
            manifest,
            status="fallback_disabled",
            reason="frame_selector_vlm_disabled_by_policy",
            wall_s=time.monotonic() - started,
        )

    vcfg = dict(vlm_config or {})
    provider = normalize_provider(vcfg.get("provider"), fallback=DEFAULT_PROVIDER)
    model_id = str(vcfg.get("model") or "").strip()
    thinking = str(vcfg.get("thinking") or "medium").strip() or "medium"

    if vlm_runner is None:
        vlm_ready, _transport, unavail_reason = check_vlm_availability(
            provider=provider,
            bridge_path=vcfg.get("bridge_path"),
            node_bin=vcfg.get("node_bin"),
            credential_path=vcfg.get("credential_path"),
            auth_path=vcfg.get("auth_path"),
            base_url=vcfg.get("base_url"),
            env_overrides=vcfg.get("env_overrides"),
        )
        if vlm_ready and not model_id:
            vlm_ready = False
            unavail_reason = "frame_selector_model_not_configured"
        if not vlm_ready:
            return _fallback_selection_result(
                manifest,
                status="fallback_unavailable",
                reason=unavail_reason or "vlm_unavailable",
                wall_s=time.monotonic() - started,
            )

    images: list[dict[str, str]] = []
    has_scene_ctx = False
    raw_ctx = manifest.get("scene_context_path") if scene_context_override is _UNSET else scene_context_override
    if isinstance(raw_ctx, (str, Path)) and str(raw_ctx).strip():
        ctx_p = Path(str(raw_ctx)).resolve()
        if ctx_p.is_file():
            images.append({"path": str(ctx_p)})
            has_scene_ctx = True

    for t in targets:
        tkey = str(t["target_key"])
        raw_p = sheet_path_overrides[tkey] if (sheet_path_overrides and tkey in sheet_path_overrides) else t["sheet_path"]
        img_p = Path(str(raw_p)).resolve()
        if not img_p.is_file():
            return _fallback_selection_result(
                manifest,
                status="fallback_error",
                reason=f"contact_sheet_missing:{tkey}",
                wall_s=time.monotonic() - started,
            )
        images.append({"path": str(img_p)})

    req: dict[str, Any] = {
        "provider": provider,
        "model": model_id or ("gpt-6.3-astra" if provider == "openai-codex" else "gpt-5.4"),
        "thinking": thinking,
        "system_prompt": FRAME_SELECTOR_SYSTEM_PROMPT,
        "user_text": build_frame_selector_user_prompt(manifest, has_scene_context_image=has_scene_ctx),
        "images": images,
    }
    cred = resolve_codex_credential_path(provider, vcfg.get("credential_path"))
    if cred:
        req["credential_path"] = cred
    for opt_k in ("auth_path", "models_path", "base_url", "api"):
        if vcfg.get(opt_k):
            req[opt_k] = vcfg[opt_k]

    try:
        raw_res = (
            vlm_runner(req)
            if vlm_runner is not None
            else invoke_vlm_request(
                req,
                bridge_path=vcfg.get("bridge_path"),
                node_bin=vcfg.get("node_bin"),
                timeout_s=float(vcfg.get("timeout_s") or 180.0),
                env_overrides=vcfg.get("env_overrides"),
            )
        )
    except Exception as exc:
        return _fallback_selection_result(
            manifest,
            status="fallback_error",
            reason=f"vlm_call_failed:{str(exc)[:240]}",
            wall_s=time.monotonic() - started,
        )

    if not isinstance(raw_res, Mapping):
        return _fallback_selection_result(
            manifest,
            status="fallback_error",
            reason=f"invalid_vlm_response_type:{type(raw_res).__name__}",
            wall_s=time.monotonic() - started,
        )

    usage = _sanitize_json_value(dict(raw_res.get("usage"))) if isinstance(raw_res.get("usage"), Mapping) else {}
    try:
        parsed = extract_json_object(str(raw_res.get("text") or ""))
    except Exception as exc:
        return _fallback_selection_result(
            manifest,
            status="fallback_error",
            reason=f"invalid_vlm_json:{str(exc)[:200]}",
            usage=usage,
            wall_s=time.monotonic() - started,
        )

    raw_sels = parsed.get("selections")
    if not isinstance(raw_sels, Mapping):
        return _fallback_selection_result(
            manifest,
            status="fallback_error",
            reason="missing_selections_mapping",
            usage=usage,
            wall_s=time.monotonic() - started,
        )

    selections: dict[str, dict[str, Any]] = {}
    vlm_accepted = 0
    vlm_rejected = 0
    ast_rejected_for_repair: list[dict[str, Any]] = []
    for t in targets:
        tkey = str(t["target_key"])
        tkind = str(t.get("kind") or "object")
        cands = [int(f) for f in (t.get("candidate_frames") or ())]
        cand_set = set(cands)
        fb_f = int(t["fallback_frame_idx"])
        item = raw_sels.get(tkey)
        if not isinstance(item, Mapping):
            vlm_rejected += 1
            selections[tkey] = {
                "frame_idx": fb_f,
                "occlusion_level": "partial",
                "geometry_route": "neural_3d",
                "bpy_script": None,
                "reason": "vlm_omitted_target_fallback",
                "source": "fallback_deterministic",
                "fallback_frame_idx": fb_f,
                "vlm_rejected_reason": "target_omitted_by_vlm",
            }
            continue

        chosen_f = _parse_strict_int(item.get("frame_idx"))
        if chosen_f is None or chosen_f not in cand_set:
            vlm_rejected += 1
            selections[tkey] = {
                "frame_idx": fb_f,
                "occlusion_level": "partial",
                "geometry_route": "neural_3d",
                "bpy_script": None,
                "reason": f"vlm_invalid_frame_idx_fallback(got={item.get('frame_idx')!r})",
                "source": "fallback_deterministic",
                "fallback_frame_idx": fb_f,
                "vlm_rejected_reason": f"frame_idx_not_in_candidates:{item.get('frame_idx')!r}",
            }
            continue

        raw_occ = str(item.get("occlusion_level") or "").strip().lower()
        occ_valid = raw_occ in VALID_OCCLUSION_LEVELS
        occ_level = raw_occ if occ_valid else "partial"
        reason_txt = str(item.get("reason") or "").strip()[:300]

        raw_route = str(item.get("geometry_route") or "neural_3d").strip().lower()
        route = raw_route if (tkind == "object" and raw_route in VALID_GEOMETRY_ROUTES) else "neural_3d"
        bpy_script: str | None = None
        route_warning: str | None = None
        if route == "parametric_blender":
            cand_script = item.get("bpy_script")
            if not isinstance(cand_script, str) or not cand_script.strip():
                route = "neural_3d"
                route_warning = "parametric_blender_missing_bpy_script_fallback_neural_3d"
            else:
                try:
                    audit_blender_script_ast(cand_script, mode="edit")
                    bpy_script = cand_script
                except (BlenderScriptSecurityError, BlenderMeshEditError) as exc:
                    err_s = str(exc)[:200]
                    route = "neural_3d"
                    route_warning = f"parametric_blender_ast_rejected_fallback_neural_3d:{err_s}"
                    ast_rejected_for_repair.append(
                        {"target_key": tkey, "error": err_s, "reason": reason_txt, "previous_script": cand_script}
                    )

        rec: dict[str, Any] = {
            "frame_idx": int(chosen_f),
            "occlusion_level": occ_level,
            "geometry_route": route,
            "bpy_script": bpy_script,
            "reason": reason_txt,
            "source": "vlm",
            "fallback_frame_idx": fb_f,
        }
        if not occ_valid:
            rec["occlusion_level_warning"] = f"invalid_occlusion_level:{raw_occ!r}"
        if route_warning:
            rec["route_warning"] = route_warning
        selections[tkey] = rec
        vlm_accepted += 1

    # Bounded 1-shot AST syntax self-repair for parametric_blender scripts rejected by the AST sandbox.
    if ast_rejected_for_repair:
        repair_lines = [
            "One or more of your `parametric_blender` scripts were rejected by the STRICT AST SANDBOX.",
            "Rewrite ONLY the listed `target_key`(s) using explicit for-loops or list comprehensions (`[...]`) — NO generator expressions, yield, async, dunders, or forbidden APIs.",
            "",
        ]
        for entry in ast_rejected_for_repair:
            repair_lines.append(f"- target_key={entry['target_key']!r} | sandbox_error={entry['error']!r}")
            repair_lines.append(f"  previous_reason={entry['reason']!r}")
            repair_lines.append("  previous_script:")
            repair_lines.append(entry["previous_script"])
            repair_lines.append("")
        repair_lines.append(
            "Return ONLY one JSON object `{\"selections\": {\"<target_key>\": {\"geometry_route\": \"parametric_blender\"|\"neural_3d\", \"bpy_script\": null|\"...\"}}}` for the listed target_key(s)."
        )
        repair_req = dict(req)
        repair_req["user_text"] = "\n".join(repair_lines)
        repair_req["images"] = []
        try:
            rep_res = (
                vlm_runner(repair_req)
                if vlm_runner is not None
                else invoke_vlm_request(
                    repair_req,
                    bridge_path=vcfg.get("bridge_path"),
                    node_bin=vcfg.get("node_bin"),
                    timeout_s=float(vcfg.get("timeout_s") or 180.0),
                    env_overrides=vcfg.get("env_overrides"),
                )
            )
            if isinstance(rep_res.get("usage"), Mapping):
                for uk in ("input", "output", "cacheRead", "cacheWrite", "totalTokens"):
                    inc_raw = rep_res["usage"].get(uk)
                    if (
                        isinstance(inc_raw, (int, float))
                        and not isinstance(inc_raw, bool)
                        and math.isfinite(float(inc_raw))
                    ):
                        prev_raw = usage.get(uk, 0)
                        prev_i = (
                            int(prev_raw)
                            if (
                                isinstance(prev_raw, (int, float))
                                and not isinstance(prev_raw, bool)
                                and math.isfinite(float(prev_raw))
                            )
                            else 0
                        )
                        usage[uk] = prev_i + int(inc_raw)
            rep_parsed = extract_json_object(str(rep_res.get("text") or ""))
            rep_sels = rep_parsed.get("selections") if isinstance(rep_parsed, Mapping) else None
            if isinstance(rep_sels, Mapping):
                for entry in ast_rejected_for_repair:
                    tkey = entry["target_key"]
                    ritem = rep_sels.get(tkey)
                    if not isinstance(ritem, Mapping):
                        continue
                    rroute = str(ritem.get("geometry_route") or "").strip().lower()
                    if rroute == "parametric_blender":
                        rscript = ritem.get("bpy_script")
                        if isinstance(rscript, str) and rscript.strip():
                            try:
                                audit_blender_script_ast(rscript, mode="edit")
                            except (BlenderScriptSecurityError, BlenderMeshEditError):
                                continue
                            selections[tkey]["geometry_route"] = "parametric_blender"
                            selections[tkey]["bpy_script"] = rscript
                            selections[tkey]["route_source"] = "vlm_ast_repaired"
                            selections[tkey].pop("route_warning", None)
        except Exception:
            pass

    if vlm_accepted == len(targets):
        status = "vlm_selected"
    elif vlm_accepted > 0:
        status = "vlm_partial_fallback"
    else:
        status = "fallback_invalid_vlm_output"

    return {
        "schema": FRAME_SELECTOR_RESULT_SCHEMA,
        "status": status,
        "provider": provider,
        "model": req["model"],
        "unavailable_reason": None,
        "vlm_accepted_count": vlm_accepted,
        "vlm_rejected_count": vlm_rejected,
        "parametric_routed_count": sum(
            1 for r in selections.values() if r.get("geometry_route") == "parametric_blender"
        ),
        "selections": selections,
        "usage": _sanitize_json_value(usage),
        "wall_s": round(time.monotonic() - started, 3),
    }


def apply_best_frame_overrides(
    *,
    discovery_dir: str | Path,
    frame_paths: Sequence[Path],
    selections_doc: Mapping[str, Any],
    discovery: ObjectDiscoveryArtifact | None = None,
) -> ObjectDiscoveryArtifact:
    """Authoritative SSOT applier for best-frame selections (inline VLM or remote resume).

    Validates every requested frame index against actual masks on disk (fail-closed: out-of-range
    or empty-mask overrides are rejected and logged without corrupting existing cutouts), exports
    updated RGBA cutouts atomically, updates ``best_frame_idx`` / ``part_best_frame_indices`` /
    ``bbox_xyxy`` / ``notes``, and atomically writes ``OBJECT_DISCOVERY.json`` and
    ``frame_selector/FRAME_SELECTOR_SELECTION.json``.
    """
    disc_dir = Path(discovery_dir).resolve()
    disc_json_path = disc_dir / "OBJECT_DISCOVERY.json"
    if discovery is None:
        if not disc_json_path.is_file():
            raise FileNotFoundError(f"OBJECT_DISCOVERY.json missing under {disc_dir}")
        discovery = ObjectDiscoveryArtifact.from_dict(json.loads(disc_json_path.read_text(encoding="utf-8")))

    if "selections" in selections_doc:
        raw_sels = selections_doc["selections"]
        if not isinstance(raw_sels, Mapping):
            raise ValueError(
                f"selections_doc['selections'] must be a mapping, got {type(raw_sels).__name__}"
            )
    else:
        raw_sels = selections_doc
    if not isinstance(raw_sels, Mapping):
        raise ValueError("selections_doc must be a mapping or contain a 'selections' mapping")

    n_frames = len(frame_paths)
    by_eid: dict[str, DiscoveredObject] = {o.entity_id: o for o in discovery.objects}
    known_targets: set[str] = set(by_eid.keys())
    for o in discovery.objects:
        for pname in (o.part_mask_npz_paths or {}).keys():
            known_targets.add(f"{o.entity_id}::{pname}")

    # Only replace frame_selector notes for targets touched in this override call (preserving untouched targets & parts).
    touched_targets = {str(k) for k in raw_sels.keys() if str(k) in known_targets}
    note_prefixes = (
        "frame_selector",
        "frame_selector_severe_occlusion",
        "frame_selector_rejected_override",
    )

    def _note_matches_target(note_str: str, target_key: str) -> bool:
        for pfx in note_prefixes:
            head = f"{pfx}:{target_key}:"
            if note_str.startswith(head) and not ("::" not in target_key and note_str.startswith(f"{pfx}:{target_key}::")):
                return True
        return False

    notes: list[str] = [
        str(n) for n in discovery.notes if not any(_note_matches_target(str(n), tk) for tk in touched_targets)
    ]

    applied_summary: dict[str, dict[str, Any]] = {}

    for tkey in sorted(raw_sels.keys()):
        if str(tkey) not in known_targets:
            notes.append(f"frame_selector_ignored_unknown_target:{tkey}")

    for obj in discovery.objects:
        eid = obj.entity_id
        with np.load(obj.mask_npz_path, allow_pickle=False) as mz:
            masks = np.asarray(mz["masks"], dtype=bool)
        if masks.shape[0] != n_frames:
            raise ValueError(f"Mask sequence length {masks.shape[0]} for {eid!r} != n_frames {n_frames}")

        entry = raw_sels.get(eid)
        if isinstance(entry, Mapping):
            req_f = _parse_strict_int(entry.get("frame_idx"))
            raw_occ = str(entry.get("occlusion_level") or "partial").strip().lower()
            occ = raw_occ if raw_occ in VALID_OCCLUSION_LEVELS else "partial"
            src = str(entry.get("source") or "override").strip() or "override"
            fb_f = _parse_strict_int(entry.get("fallback_frame_idx"))
            raw_route = str(entry.get("geometry_route") or "neural_3d").strip().lower()
            eff_route = "neural_3d"
            eff_script: str | None = None
            route_rej: str | None = None
            if raw_route == "parametric_blender":
                cand_sc = entry.get("bpy_script")
                if isinstance(cand_sc, str) and cand_sc.strip():
                    try:
                        audit_blender_script_ast(cand_sc, mode="edit")
                        eff_route = "parametric_blender"
                        eff_script = cand_sc
                    except (BlenderScriptSecurityError, BlenderMeshEditError) as exc:
                        route_rej = f"ast_rejected:{str(exc)[:180]}"
                else:
                    route_rej = "missing_bpy_script"

            if req_f is None or req_f < 0 or req_f >= n_frames or int(masks[req_f].sum()) == 0:
                notes.append(
                    f"frame_selector_rejected_override:{eid}:req={_json_safe_scalar(entry.get('frame_idx'))!r}:kept=f{obj.best_frame_idx}"
                )
                obj.geometry_route = "neural_3d"
                obj.parametric_bpy_script = None
                applied_summary[eid] = {
                    "frame_idx": int(obj.best_frame_idx),
                    "applied": False,
                    "rejected_frame_idx": _json_safe_scalar(entry.get("frame_idx")),
                    "source": "kept_existing",
                    "occlusion_level": occ,
                    "geometry_route": "neural_3d",
                }
            else:
                prev_f = int(obj.best_frame_idx)
                cutout_dst = _assert_within_dir(
                    Path(obj.cutout_rgba_path), disc_dir, label=f"cutout_rgba_path({eid})"
                )
                if req_f != prev_f or not cutout_dst.is_file():
                    export_rgba_cutout(frame_paths[req_f], masks[req_f], cutout_dst)
                ys, xs = np.where(masks[req_f])
                obj.best_frame_idx = int(req_f)
                obj.bbox_xyxy = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]
                obj.geometry_route = eff_route
                obj.parametric_bpy_script = eff_script
                fb_tag = f":fallback_f{fb_f}" if fb_f is not None else ""
                notes.append(f"frame_selector:{eid}:f{req_f}:source={src}:occlusion={occ}:route={eff_route}{fb_tag}")
                if occ == "severe":
                    notes.append(f"frame_selector_severe_occlusion:{eid}:f{req_f}")
                app_rec: dict[str, Any] = {
                    "frame_idx": int(req_f),
                    "prev_frame_idx": prev_f,
                    "applied": True,
                    "source": src,
                    "occlusion_level": occ,
                    "geometry_route": eff_route,
                    "reason": str(entry.get("reason") or "")[:300],
                }
                if route_rej:
                    app_rec["route_rejected_reason"] = route_rej
                applied_summary[eid] = app_rec

        # Apply articulated part overrides under the exact same validation & atomic export contract.
        for pname, pm_path in (obj.part_mask_npz_paths or {}).items():
            tkey = f"{eid}::{pname}"
            pentry = raw_sels.get(tkey)
            if not isinstance(pentry, Mapping):
                continue
            pm_p = Path(pm_path)
            if not pm_p.is_file():
                notes.append(f"frame_selector_rejected_override:{tkey}:missing_part_mask")
                continue
            with np.load(pm_p, allow_pickle=False) as pmz:
                pmasks = np.asarray(pmz["masks"], dtype=bool)
            if pmasks.shape[0] != n_frames:
                raise ValueError(f"Part mask length {pmasks.shape[0]} for {tkey!r} != n_frames {n_frames}")
            req_pf = _parse_strict_int(pentry.get("frame_idx"))
            raw_occ = str(pentry.get("occlusion_level") or "partial").strip().lower()
            occ = raw_occ if raw_occ in VALID_OCCLUSION_LEVELS else "partial"
            src = str(pentry.get("source") or "override").strip() or "override"
            fb_pf = _parse_strict_int(pentry.get("fallback_frame_idx"))
            cur_pf = obj.part_best_frame_indices.get(pname)
            if req_pf is None or req_pf < 0 or req_pf >= n_frames or int(pmasks[req_pf].sum()) == 0:
                notes.append(f"frame_selector_rejected_override:{tkey}:req={_json_safe_scalar(pentry.get('frame_idx'))!r}")
                applied_summary[tkey] = {
                    "frame_idx": int(cur_pf) if cur_pf is not None else None,
                    "applied": False,
                    "rejected_frame_idx": _json_safe_scalar(pentry.get("frame_idx")),
                    "source": "kept_existing",
                    "occlusion_level": occ,
                }
                continue
            raw_pcut = (
                Path(obj.part_cutout_rgba_paths[pname])
                if pname in obj.part_cutout_rgba_paths
                else (disc_dir / f"cutout_{_safe_filename_token(eid)}_{_safe_filename_token(pname)}.png")
            )
            pcut_dst = _assert_within_dir(raw_pcut, disc_dir, label=f"part_cutout_rgba_path({tkey})")
            if cur_pf != req_pf or not pcut_dst.is_file():
                export_rgba_cutout(frame_paths[req_pf], pmasks[req_pf], pcut_dst)
            obj.part_cutout_rgba_paths[pname] = str(pcut_dst)
            obj.part_best_frame_indices[pname] = int(req_pf)
            fb_tag = f":fallback_f{fb_pf}" if fb_pf is not None else ""
            notes.append(f"frame_selector:{tkey}:f{req_pf}:source={src}:occlusion={occ}{fb_tag}")
            if occ == "severe":
                notes.append(f"frame_selector_severe_occlusion:{tkey}:f{req_pf}")
            applied_summary[tkey] = {
                "frame_idx": int(req_pf),
                "prev_frame_idx": int(cur_pf) if cur_pf is not None else None,
                "applied": True,
                "source": src,
                "occlusion_level": occ,
                "reason": str(pentry.get("reason") or "")[:300],
            }

    discovery.notes = notes
    _write_json_atomic(disc_json_path, discovery.to_dict())
    _write_json_atomic(
        disc_dir / "frame_selector" / "FRAME_SELECTOR_SELECTION.json",
        _sanitize_json_value(
            {
                "schema": FRAME_SELECTOR_RESULT_SCHEMA,
                "status": str(selections_doc.get("status") or "override_applied"),
                "provider": selections_doc.get("provider"),
                "model": selections_doc.get("model"),
                "usage": dict(selections_doc.get("usage") or {})
                if isinstance(selections_doc.get("usage"), Mapping)
                else {},
                "applied": applied_summary,
            }
        ),
    )
    return discovery


def _validate_remote_contained_posix_file(
    raw_path: str,
    expected_parent_dir: str,
    *,
    allowed_suffixes: frozenset[str],
    label: str,
    file_kind: str = "a file",
) -> str:
    """SSOT validator for remote POSIX file paths: rejects control chars, trailing '/', traversal, or escape."""
    if not isinstance(raw_path, str):
        raise ValueError(f"Unsafe non-string {label} path: {raw_path!r}")
    if any(ord(c) < 32 or ord(c) == 127 for c in raw_path):
        raise ValueError(f"Unsafe control character in {label} path: {raw_path!r}")
    raw = raw_path.strip()
    if not raw or raw.endswith("/"):
        raise ValueError(f"Unsafe empty or directory-suffixed {label} path: {raw_path!r}")

    if not isinstance(expected_parent_dir, str) or any(
        ord(c) < 32 or ord(c) == 127 for c in expected_parent_dir
    ):
        raise ValueError(f"Unsafe expected parent directory for {label}: {expected_parent_dir!r}")
    base_str = expected_parent_dir.strip().rstrip("/")
    base = PurePosixPath(base_str) if base_str else PurePosixPath("/")
    if not base_str or not base.is_absolute() or ".." in base.parts:
        raise ValueError(f"Unsafe expected parent directory for {label}: {expected_parent_dir!r}")

    cand = PurePosixPath(raw)
    if not cand.is_absolute() or ".." in cand.parts or cand == base:
        raise ValueError(f"Unsafe {label} path: {raw_path!r}")
    try:
        rel = cand.relative_to(base)
    except ValueError as exc:
        raise ValueError(f"{label} {raw_path!r} escapes expected directory {str(base)!r}") from exc
    if not rel.parts or cand.suffix.lower() not in allowed_suffixes:
        raise ValueError(
            f"{label} must be {file_kind} ({sorted(allowed_suffixes)}) inside {str(base)!r}, got {raw_path!r}"
        )
    return str(cand)


def validate_remote_sheet_path(remote_sheet_path: str, remote_discovery_dir: str) -> str:
    """Reject path traversal, control chars, trailing '/', non-images, or sheets outside ``<remote_discovery_dir>/frame_selector``."""
    base = str(PurePosixPath(str(remote_discovery_dir).rstrip("/")) / "frame_selector")
    return _validate_remote_contained_posix_file(
        remote_sheet_path,
        base,
        allowed_suffixes=_VALID_SHEET_EXTS,
        label="remote contact sheet",
        file_kind="an image file",
    )


def validate_remote_manifest_path(remote_manifest_path: str, expected_parent_dir: str) -> str:
    """Reject path traversal, control chars, trailing '/', non-JSON, or manifests outside ``expected_parent_dir``."""
    return _validate_remote_contained_posix_file(
        remote_manifest_path,
        expected_parent_dir,
        allowed_suffixes=frozenset({".json"}),
        label="remote manifest",
        file_kind="a JSON file",
    )


__all__ = [
    "FRAME_SELECTOR_MANIFEST_SCHEMA",
    "FRAME_SELECTOR_RESULT_SCHEMA",
    "FRAME_SELECTOR_SYSTEM_PROMPT",
    "VALID_OCCLUSION_LEVELS",
    "apply_best_frame_overrides",
    "build_frame_selector_user_prompt",
    "build_object_contact_sheets",
    "export_rgba_cutout",
    "sample_candidate_frames",
    "select_best_frames_with_vlm",
    "select_fallback_best_frame",
    "validate_remote_manifest_path",
    "validate_remote_sheet_path",
]
