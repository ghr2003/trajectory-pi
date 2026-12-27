"""Stage B: Open-vocabulary multi-frame object discovery and SAM3 temporal mask propagation.

Zero closed-set object or anatomy whitelists:
  - Accepts optional open-vocabulary descriptions (from VLM or caller metadata), OR
  - Automatically discovers moving/tabletop foreground objects purely from 3D height above
    the fitted tabletop plane (``z > 1.5 cm``) and cross-frame motion energy when running
    without an external VLM, then passes geometric point/box prompts to SAM3.
  - Produces per-object binary masks ``(N, H, W)``, temporal visibility masks, and best
    unoccluded RGBA cutouts for Stage C 3D asset generation.
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from pass1.intake.policy import DEFAULT_RECON_POLICY, ReconPolicyConfig
from pass1.recon.contracts import DiscoveredObject, ObjectDiscoveryArtifact, SceneGeometryArtifact
from pass1.recon.frame_selector import (
    apply_best_frame_overrides,
    build_object_contact_sheets,
    export_rgba_cutout,
    select_best_frames_with_vlm,
    select_fallback_best_frame,
)


def _sanitize_entity_id(raw: str, used: set[str], idx: int) -> str:
    clean = re.sub(r"[^A-Za-z0-9_]+", "_", str(raw or "").strip().lower()).strip("_")
    if not clean or not clean[0].isalpha() or clean == "robot" or clean.startswith("hand_"):
        clean = f"object_{idx}"
    base = clean[:32]
    cand = base
    n = 1
    while cand in used:
        cand = f"{base}_{n}"
        n += 1
    used.add(cand)
    return cand


def _discover_foreground_clusters_from_geometry(
    scene_geom: SceneGeometryArtifact,
    *,
    max_objects: int | None = None,
    min_height_above_table_m: float = 0.015,
    max_height_above_table_m: float = 0.70,
    min_cluster_pixels: int = 200,
    exclude_mask: np.ndarray | None = None,
    id_offset: int = 0,
    policy: ReconPolicyConfig = DEFAULT_RECON_POLICY,
) -> list[dict[str, Any]]:
    """Geometry-only open-vocabulary foreground object proposal above the z=0 tabletop plane.

    Uses connected components on pixels whose 3D world height sits cleanly above the tabletop
    and within workspace depth range (never assumes any object category or color).
    """
    import cv2

    eff_max_objects = int(policy.discovery_max_objects if max_objects is None else max_objects)
    ws_depth_ceil = float(policy.discovery_max_workspace_depth_m)
    table_depth_margin = float(policy.discovery_table_depth_margin_m)
    max_base_h = float(policy.discovery_max_base_height_m)

    K = np.asarray(scene_geom.K, dtype=np.float64)
    with np.load(scene_geom.depth_maps_npz, allow_pickle=False) as dz:
        depth_maps = np.asarray(dz["depth_m"], dtype=np.float64)
    with np.load(scene_geom.T_world_camera_npz, allow_pickle=False) as cz:
        T_wc = np.asarray(cz["T_world_camera"], dtype=np.float64)

    n_frames, h, w = depth_maps.shape
    # Inspect frame 0 (usually clearest unoccluded tabletop view before hand grabs object)
    d0 = depth_maps[0]
    T0 = T_wc[0]
    uu, vv = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    valid = np.isfinite(d0) & (d0 >= 0.08) & (d0 <= ws_depth_ceil)
    x_c = (uu - K[0, 2]) * d0 / K[0, 0]
    y_c = (vv - K[1, 2]) * d0 / K[1, 1]
    z_c = d0
    # World Z = R_wc[2, :] @ p_cam + t_wc[2]
    z_w = T0[2, 0] * x_c + T0[2, 1] * y_c + T0[2, 2] * z_c + T0[2, 3]

    # Exclude image border margins (often arm/torso/wall entering frame)
    margin_x, margin_y = max(8, w // 25), max(8, h // 25)
    roi = np.zeros((h, w), dtype=bool)
    roi[margin_y : h - margin_y, margin_x : w - margin_x] = True

    # Bound depth to the tabletop plane envelope so background walls/shelves beyond the table are excluded
    table_px = valid & (np.abs(z_w) <= 0.025)
    max_ws_depth = ws_depth_ceil
    if int(np.sum(table_px)) >= 200:
        max_ws_depth = min(ws_depth_ceil, float(np.percentile(d0[table_px], 95)) + table_depth_margin)

    fg = valid & roi & (d0 <= max_ws_depth) & (z_w >= min_height_above_table_m) & (z_w <= max_height_above_table_m)
    if exclude_mask is not None:
        ex_arr = np.asarray(exclude_mask, dtype=bool)
        if ex_arr.shape != (h, w):
            raise ValueError(f"exclude_mask shape {ex_arr.shape} != depth image shape {(h, w)}")
        fg = fg & (~ex_arr)
    fg_u8 = (fg.astype(np.uint8) * 255)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_OPEN, kernel)
    fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_CLOSE, kernel)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(fg_u8, connectivity=8)
    max_cluster_area = int(0.35 * h * w)
    comps: list[tuple[int, int]] = []
    relaxed_comps: list[tuple[int, int]] = []
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < min_cluster_pixels or area > max_cluster_area:
            continue
        top_y = int(stats[lbl, cv2.CC_STAT_TOP])
        mask_lbl = labels == lbl
        # Tabletop objects rest near the tabletop plane (base p05 <= max_base_h), not high on wall shelves
        base_z = float(np.percentile(z_w[mask_lbl], 5))
        relaxed_comps.append((area, lbl))
        if top_y <= margin_y + 2:
            continue
        if base_z > max_base_h:
            continue
        comps.append((area, lbl))
    if not comps:
        comps = relaxed_comps
    comps.sort(reverse=True)

    proposals: list[dict[str, Any]] = []
    for idx, (area, lbl) in enumerate(comps[:eff_max_objects]):
        x, y, bw, bh = (
            int(stats[lbl, cv2.CC_STAT_LEFT]),
            int(stats[lbl, cv2.CC_STAT_TOP]),
            int(stats[lbl, cv2.CC_STAT_WIDTH]),
            int(stats[lbl, cv2.CC_STAT_HEIGHT]),
        )
        cx, cy = float(centroids[lbl][0]), float(centroids[lbl][1])
        proposals.append(
            {
                "entity_id": f"object_{idx + id_offset}",
                "description": f"foreground_object_{idx + id_offset}",
                "kinematic_type": "rigid",
                "seed_frame": 0,
                "point_uv": [cx, cy],
                "bbox_xyxy": [float(x), float(y), float(x + bw), float(y + bh)],
                "area_px": area,
                "seed_mask": (labels == lbl),
            }
        )
    return proposals


def _propagate_depth_color_masks_fallback(
    frame_paths: Sequence[Path],
    depth_maps: np.ndarray,
    K: np.ndarray,
    T_wc: np.ndarray,
    seed_mask: np.ndarray,
    *,
    min_height_m: float = 0.012,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic lightweight fallback propagation when SAM3 worker is unavailable (unit tests / CPU)."""
    import cv2

    n_frames, h, w = depth_maps.shape
    masks = np.zeros((n_frames, h, w), dtype=bool)
    obs = np.zeros(n_frames, dtype=bool)
    masks[0] = seed_mask
    obs[0] = bool(np.sum(seed_mask) >= 30)

    prev_img = cv2.imread(str(frame_paths[0]), cv2.IMREAD_GRAYSCALE)
    prev_mask = seed_mask.copy()
    for t in range(1, n_frames):
        cur_img = cv2.imread(str(frame_paths[t]), cv2.IMREAD_GRAYSCALE)
        ys, xs = np.where(prev_mask)
        if len(ys) < 20:
            masks[t] = prev_mask
            obs[t] = False
            prev_img = cur_img
            continue
        # Estimate median 2D shift using sparse Lucas-Kanade optical flow inside previous mask
        step = max(1, len(ys) // 60)
        pts0 = np.stack([xs[::step], ys[::step]], axis=-1).astype(np.float32).reshape(-1, 1, 2)
        pts1, st, _ = cv2.calcOpticalFlowPyrLK(prev_img, cur_img, pts0, None)
        good = (st.reshape(-1) == 1) if st is not None else np.zeros(len(pts0), dtype=bool)
        if int(np.sum(good)) >= 5:
            delta = np.median(pts1.reshape(-1, 2)[good] - pts0.reshape(-1, 2)[good], axis=0)
            dx, dy = float(delta[0]), float(delta[1])
            M = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
            warped = cv2.warpAffine(prev_mask.astype(np.uint8) * 255, M, (w, h), flags=cv2.INTER_NEAREST) > 127
            masks[t] = warped
            obs[t] = bool(np.sum(warped) >= 30)
            prev_mask = warped
        else:
            masks[t] = prev_mask
            obs[t] = False
        prev_img = cur_img
    return masks, obs


def _mask_depth_3d_summary(
    mask_2d: np.ndarray,
    depth_2d: np.ndarray,
    K: np.ndarray,
    T_wc_t: np.ndarray,
    policy: ReconPolicyConfig,
) -> tuple[float | None, np.ndarray | None, np.ndarray | None]:
    """Compute valid depth median and 3D world-space [p10, p90] AABB for a single-frame mask."""
    min_d = float(policy.min_valid_depth_m)
    max_d = min(3.5, float(policy.max_valid_depth_m))
    ys, xs = np.where(mask_2d)
    if len(ys) < 20:
        return None, None, None
    stride = max(1, len(ys) // 600)
    ys_s = ys[::stride]
    xs_s = xs[::stride]
    z = depth_2d[ys_s, xs_s]
    ok = np.isfinite(z) & (z >= min_d) & (z <= max_d)
    if int(np.sum(ok)) < 15:
        return None, None, None
    zv = z[ok].astype(np.float64)
    uv_x = xs_s[ok].astype(np.float64)
    uv_y = ys_s[ok].astype(np.float64)
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    pts_c = np.stack([(uv_x - cx) * zv / fx, (uv_y - cy) * zv / fy, zv], axis=-1)
    pts_w = (pts_c @ T_wc_t[:3, :3].T) + T_wc_t[:3, 3][None, :]
    return float(np.median(zv)), np.percentile(pts_w, 10, axis=0), np.percentile(pts_w, 90, axis=0)


def deduplicate_discovered_mask_candidates(
    candidates: Sequence[dict[str, Any]],
    depth_maps: np.ndarray,
    K: np.ndarray,
    T_wc: np.ndarray,
    *,
    policy: ReconPolicyConfig = DEFAULT_RECON_POLICY,
    is_explicit_prompts: bool = False,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Deterministic 2-step Stage-B mask cleanup & overlap deduplication.

    Step 1 (2nd-pass residual candidates only):
      - Record ``swallow_ratio`` against 1st-pass masks BEFORE subtraction.
      - Subtract 1st-pass foreground per frame (``m_clean[t] = m_raw[t] & ~covered_pass1[t]``).
      - Discard 2nd-pass candidates whose post-subtraction peak area falls below
        ``policy.discovery_residual_min_pixels``.

    Step 2 (cross-candidate duplicate merge):
      - Two candidates are duplicate segmentations of the same physical object iff:
          (a) symmetric 2D ``IoU >= policy.discovery_dedup_mask_iou``, OR
          (b) ``containment >= policy.discovery_dedup_mask_containment`` AND
              symmetric ``area_ratio >= policy.discovery_dedup_min_area_ratio`` AND
              (3D median-depth diff <= ``policy.discovery_dedup_depth_overlap_tol_m`` with
               overlapping 3D world AABBs, when depth is available).
        Bare one-sided containment is NEVER sufficient, protecting small objects inside
        containers/trays and depth-separated occluders.
      - Explicit ``--prompts-json`` mode records advisory notes without hard-dropping named prompts.
      - Auto-discovery mode keeps the cleaner survivor (lower ``swallow_ratio``, higher
        ``observed_frame_count``, earlier pass/index).
    """
    notes: list[str] = []
    if not candidates:
        return [], notes

    n_frames, h, w = depth_maps.shape
    res_min_px = int(policy.discovery_residual_min_pixels)
    iou_thr = float(policy.discovery_dedup_mask_iou)
    cont_thr = float(policy.discovery_dedup_mask_containment)
    area_ratio_thr = float(policy.discovery_dedup_min_area_ratio)
    depth_tol = float(policy.discovery_dedup_depth_overlap_tol_m)

    # Step 1: 1st-pass foreground subtraction for 2nd-pass residual candidates
    pass1_cands = [c for c in candidates if int(c.get("pass_idx", 1)) == 1]
    covered_pass1 = np.zeros((n_frames, h, w), dtype=bool)
    for c1 in pass1_cands:
        covered_pass1 |= np.asarray(c1["masks"], dtype=bool)

    step1_kept: list[dict[str, Any]] = []
    for idx, raw in enumerate(candidates):
        cand = dict(raw)
        cand.setdefault("orig_index", idx)
        masks = np.asarray(cand["masks"], dtype=bool)
        obs = np.asarray(cand["obs"], dtype=bool).copy()
        pass_idx = int(cand.get("pass_idx", 1))
        swallow_ratio = float(cand.get("swallow_ratio", 0.0))

        if pass_idx >= 2 and pass1_cands and not is_explicit_prompts:
            raw_total = int(np.sum(masks))
            if raw_total > 0:
                overlap_with_p1 = float(np.sum(masks & covered_pass1)) / float(raw_total)
                max_p1_swallow = 0.0
                for c1 in pass1_cands:
                    m1 = np.asarray(c1["masks"], dtype=bool)
                    a1 = int(np.sum(m1))
                    if a1 > 0:
                        max_p1_swallow = max(max_p1_swallow, float(np.sum(masks & m1)) / float(a1))
                swallow_ratio = max(swallow_ratio, overlap_with_p1, max_p1_swallow)
            cleaned = masks & (~covered_pass1)
            clean_areas = cleaned.reshape(n_frames, -1).sum(axis=1)
            peak_clean = int(clean_areas.max()) if n_frames > 0 else 0
            obs_after = obs & (clean_areas >= 30)
            if peak_clean < res_min_px or int(np.sum(obs_after)) == 0:
                reason_tag = f"peak_px={peak_clean}<{res_min_px}" if peak_clean < res_min_px else f"obs=0(peak_px={peak_clean})"
                notes.append(
                    f"residual_dropped_after_fg_sub:{cand['entity_id']}:"
                    f"{reason_tag}:swallow={swallow_ratio:.3f}"
                )
                continue
            if int(np.sum(cleaned)) != int(np.sum(masks)):
                cand["mask_modified"] = True
                notes.append(
                    f"residual_fg_subtracted:{cand['entity_id']}:"
                    f"peak_px={peak_clean}:swallow={swallow_ratio:.3f}"
                )
            masks = cleaned
            obs = obs_after

        cand["masks"] = masks
        cand["obs"] = obs
        cand["swallow_ratio"] = round(float(swallow_ratio), 6)
        cand["observed_frame_count"] = int(np.sum(obs))
        step1_kept.append(cand)

    if len(step1_kept) <= 1:
        return step1_kept, notes

    # Step 2: Cross-candidate duplicate detection & survivor ranking
    def _pair_duplicate_metrics(ca: dict[str, Any], cb: dict[str, Any]) -> dict[str, Any]:
        ma = ca["masks"]
        mb = cb["masks"]
        aa = ma.reshape(n_frames, -1).sum(axis=1)
        ab = mb.reshape(n_frames, -1).sum(axis=1)
        joint = np.where((aa > 0) & (ab > 0))[0]
        if len(joint) == 0:
            return {"is_dup": False, "iou": 0.0, "containment": 0.0, "area_ratio": 0.0}
        if len(joint) > 16:
            sample_idx = np.linspace(0, len(joint) - 1, 16, dtype=int)
            joint = joint[sample_idx]
        inter_list = []
        union_list = []
        aa_list = []
        ab_list = []
        for t in joint:
            mt_a = ma[t]
            mt_b = mb[t]
            inter_t = int(np.sum(mt_a & mt_b))
            a_t = int(aa[t])
            b_t = int(ab[t])
            inter_list.append(inter_t)
            union_list.append(a_t + b_t - inter_t)
            aa_list.append(a_t)
            ab_list.append(b_t)
        inter_tot = float(sum(inter_list))
        union_tot = float(max(1, sum(union_list)))
        sum_a = float(max(1, sum(aa_list)))
        sum_b = float(max(1, sum(ab_list)))
        iou = inter_tot / union_tot
        containment = inter_tot / min(sum_a, sum_b)
        area_ratio = min(sum_a, sum_b) / max(sum_a, sum_b)

        def _check_3d_depth_consistent() -> tuple[bool, float | None]:
            best_t = int(joint[int(np.argmax(inter_list))])
            m_a_t = ma[best_t]
            m_b_t = mb[best_t]
            excl_a = m_a_t & (~m_b_t)
            excl_b = m_b_t & (~m_a_t)
            # When IoU is very high (>= 0.85, e.g. 1-px vertical jitter on an angled tray), exclusive strips lie
            # on opposite near/far borders of the same tilted surface -> compare full-mask median depths!
            # When IoU < 0.85 (asymmetric occlusion), compare exclusive non-overlapping pixels to defeat depth contamination.
            use_excl = iou < 0.85
            depth_mask_a = excl_a if (use_excl and int(np.sum(excl_a)) >= 30) else m_a_t
            depth_mask_b = excl_b if (use_excl and int(np.sum(excl_b)) >= 30) else m_b_t
            za, _, _ = _mask_depth_3d_summary(depth_mask_a, depth_maps[best_t], K, T_wc[best_t], policy)
            zb, _, _ = _mask_depth_3d_summary(depth_mask_b, depth_maps[best_t], K, T_wc[best_t], policy)
            _, lo_a, hi_a = _mask_depth_3d_summary(m_a_t, depth_maps[best_t], K, T_wc[best_t], policy)
            _, lo_b, hi_b = _mask_depth_3d_summary(m_b_t, depth_maps[best_t], K, T_wc[best_t], policy)
            if za is not None and zb is not None and lo_a is not None and lo_b is not None:
                dz = abs(za - zb)
                aabb_overlap = bool(
                    np.all(hi_a + depth_tol >= lo_b) and np.all(hi_b + depth_tol >= lo_a)
                )
                return bool(dz <= depth_tol and aabb_overlap), dz
            return True, None

        if iou >= iou_thr:
            depth_ok, dz = _check_3d_depth_consistent()
            if depth_ok:
                out_m: dict[str, Any] = {
                    "is_dup": True,
                    "reason": "symmetric_iou",
                    "iou": round(iou, 4),
                    "containment": round(containment, 4),
                    "area_ratio": round(area_ratio, 4),
                }
                if dz is not None:
                    out_m["depth_diff_m"] = round(dz, 4)
                return out_m

        if containment >= cont_thr and area_ratio >= area_ratio_thr:
            # Verify 3D depth & world AABB agreement on the peak-overlap frame so depth-separated
            # occluders or objects inside boxes are never mistakenly merged.
            depth_ok, dz = _check_3d_depth_consistent()
            if depth_ok:
                return {
                    "is_dup": True,
                    "reason": "containment_area_depth_3d" if dz is not None else "containment_area_no_depth",
                    "iou": round(iou, 4),
                    "containment": round(containment, 4),
                    "area_ratio": round(area_ratio, 4),
                    **({"depth_diff_m": round(dz, 4)} if dz is not None else {}),
                }

        return {
            "is_dup": False,
            "iou": round(iou, 4),
            "containment": round(containment, 4),
            "area_ratio": round(area_ratio, 4),
        }

    def _survivor_rank(c: dict[str, Any]) -> tuple[Any, ...]:
        # Lower tuple wins: prefer clean masks with lower swallow_ratio, more observed frames, earlier pass/order.
        sw = float(c.get("swallow_ratio", 0.0))
        return (
            1 if sw > 0.05 else 0,
            round(sw, 3),
            -int(c.get("observed_frame_count", 0)),
            int(c.get("pass_idx", 1)),
            int(c.get("orig_index", 0)),
        )

    if is_explicit_prompts:
        for i in range(len(step1_kept)):
            for j in range(i + 1, len(step1_kept)):
                m = _pair_duplicate_metrics(step1_kept[i], step1_kept[j])
                if m["is_dup"]:
                    notes.append(
                        f"explicit_prompt_mask_overlap_advisory:{step1_kept[i]['entity_id']}:{step1_kept[j]['entity_id']}:"
                        f"iou={m['iou']}:cont={m['containment']}:reason={m.get('reason')}"
                    )
        return step1_kept, notes

    ordered = sorted(step1_kept, key=_survivor_rank)
    survivors: list[dict[str, Any]] = []
    for cand in ordered:
        dup_of: dict[str, Any] | None = None
        dup_metrics: dict[str, Any] | None = None
        for kept in survivors:
            m = _pair_duplicate_metrics(cand, kept)
            if m["is_dup"]:
                dup_of = kept
                dup_metrics = m
                break
        if dup_of is not None and dup_metrics is not None:
            notes.append(
                f"dedup_dropped_mask:{cand['entity_id']}:duplicate_of={dup_of['entity_id']}:"
                f"reason={dup_metrics.get('reason')}:iou={dup_metrics['iou']}:cont={dup_metrics['containment']}:"
                f"swallow_dropped={cand['swallow_ratio']:.3f}:swallow_kept={dup_of['swallow_ratio']:.3f}"
            )
            continue
        survivors.append(cand)

    # Restore stable discovery order before compact auto-ID renumbering
    survivors.sort(key=lambda c: int(c.get("orig_index", 0)))
    return survivors, notes


def run_object_discovery_stage(
    *,
    scene_geom: SceneGeometryArtifact,
    deployment: Mapping[str, Any],
    out_dir: str | Path,
    object_prompts: Sequence[Mapping[str, Any]] | None = None,
    hand_sides: Sequence[str] | None = None,
    use_sam3_worker: bool = True,
    policy: ReconPolicyConfig = DEFAULT_RECON_POLICY,
    vlm_config: Mapping[str, Any] | None = None,
    vlm_runner: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    skip_inline_vlm: bool = False,
) -> ObjectDiscoveryArtifact:
    """Run Stage B open-vocabulary object discovery and SAM3 temporal video mask propagation."""
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    frames_dir = Path(scene_geom.frames_dir)
    frame_paths = sorted(frames_dir.glob("*.jpg"))
    if not frame_paths:
        frame_paths = sorted(frames_dir.glob("*.png"))
    n_frames = len(frame_paths)
    if n_frames != int(scene_geom.frame_count):
        raise ValueError(
            f"Stage B frame count mismatch: frames_dir has {n_frames} images vs scene_geom.frame_count={scene_geom.frame_count}"
        )

    recon_cfg = deployment.get("recon") if isinstance(deployment.get("recon"), Mapping) else {}
    sam3_py = str(recon_cfg.get("sam3_python") or "")
    worker_script = Path(__file__).resolve().parent / "backends" / "sam3_worker.py"

    used_ids: set[str] = set()
    prompts_list: list[dict[str, Any]] = []
    discovery_backend = "explicit_open_vocab_prompts"
    seed_masks_by_id: dict[str, np.ndarray] = {}

    if object_prompts:
        for idx, item in enumerate(object_prompts):
            eid = _sanitize_entity_id(str(item.get("entity_id") or item.get("description") or f"object_{idx}"), used_ids, idx)
            prompts_list.append(
                {
                    "entity_id": eid,
                    "description": str(item.get("description") or eid),
                    "kinematic_type": str(item.get("kinematic_type") or "rigid"),
                    "seed_frame": int(item.get("seed_frame") or 0),
                    "point_uv": item.get("point_uv"),
                    "bbox_xyxy": item.get("bbox_xyxy"),
                    "part_descriptions": list(item.get("part_descriptions") or []),
                }
            )
    else:
        discovery_backend = "geometry_above_table_connected_components"
        clusters = _discover_foreground_clusters_from_geometry(scene_geom, policy=policy)
        if not clusters:
            raise RuntimeError(
                "Stage B object discovery found 0 foreground clusters above the fitted tabletop plane; "
                "provide explicit open-vocabulary object_prompts or verify tabletop alignment."
            )
        for idx, cl in enumerate(clusters):
            eid = _sanitize_entity_id(cl["entity_id"], used_ids, idx)
            seed_masks_by_id[eid] = cl["seed_mask"]
            prompts_list.append(
                {
                    "entity_id": eid,
                    "description": cl["description"],
                    "kinematic_type": cl["kinematic_type"],
                    "seed_frame": int(cl["seed_frame"]),
                    "point_uv": cl["point_uv"],
                    "bbox_xyxy": cl["bbox_xyxy"],
                    "part_descriptions": [],
                }
            )

    sam3_result: dict[str, Any] | None = None
    segmentation_backend = "lk_depth_mask_propagation"
    if use_sam3_worker and sam3_py and Path(sam3_py).is_file() and worker_script.is_file():
        prompts_json = out / "sam3_prompts.json"
        prompts_json.write_text(json.dumps({"objects": prompts_list}, indent=2), encoding="utf-8")
        sam3_out = out / "sam3_masks"
        sam3_out.mkdir(parents=True, exist_ok=True)
        cmd = [
            sam3_py,
            "-B",
            str(worker_script),
            "--video",
            scene_geom.video_path,
            "--frames-dir",
            str(frames_dir),
            "--prompts-json",
            str(prompts_json),
            "--out-dir",
            str(sam3_out),
        ]
        if recon_cfg.get("sam3_root"):
            cmd.extend(["--sam3-root", str(recon_cfg["sam3_root"])])
        if recon_cfg.get("sam3_checkpoint"):
            cmd.extend(["--sam3-checkpoint", str(recon_cfg["sam3_checkpoint"])])
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if proc.returncode == 0 and (sam3_out / "SAM3_RESULT.json").is_file():
            sam3_result = json.loads((sam3_out / "SAM3_RESULT.json").read_text(encoding="utf-8"))
            segmentation_backend = str(sam3_result.get("backend") or "sam3_video_propagation")
        else:
            # Explicit failure if prompts had NO geometric seed mask fallback
            if not seed_masks_by_id:
                raise RuntimeError(
                    f"sam3_worker failed (exit {proc.returncode}) and no geometric seed masks exist:\n"
                    f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
                )

    with np.load(scene_geom.depth_maps_npz, allow_pickle=False) as dz:
        depth_maps = np.asarray(dz["depth_m"], dtype=np.float64)
    if depth_maps.shape[0] != n_frames:
        raise ValueError(f"Stage B depth_maps length {depth_maps.shape[0]} != frame_paths length {n_frames}")
    with np.load(scene_geom.T_world_camera_npz, allow_pickle=False) as cz:
        T_wc = np.asarray(cz["T_world_camera"], dtype=np.float64)
    K = np.asarray(scene_geom.K, dtype=np.float64)

    discovered: list[DiscoveredObject] = []
    notes: list[str] = []
    sam3_by_id = {row["entity_id"]: row for row in (sam3_result.get("objects") or [])} if sam3_result else {}

    # 2nd-pass residual support discovery (geometry-only mode): if an object rested atop an unmodeled
    # block/tray/stand (merged in 1st-pass connected components), SAM3 segmented the top object and left
    # a large unexplained tabletop-resting residual component -> discover it automatically!
    max_disc_objects = int(policy.discovery_max_objects)
    res_min_px = int(policy.discovery_residual_min_pixels)
    if not object_prompts and sam3_result is not None and len(prompts_list) < max_disc_objects:
        covered0 = np.zeros(depth_maps.shape[1:], dtype=bool)
        for row in sam3_result.get("objects") or []:
            mp = Path(row["mask_npz_path"]).resolve()
            if mp.is_file():
                with np.load(mp, allow_pickle=False) as mz:
                    m0 = np.asarray(mz["masks"][0], dtype=bool)
                if m0.shape == covered0.shape:
                    covered0 |= m0
        if int(np.sum(covered0)) > 0:
            res_clusters = _discover_foreground_clusters_from_geometry(
                scene_geom,
                max_objects=max(1, max_disc_objects - len(prompts_list)),
                min_cluster_pixels=res_min_px,
                exclude_mask=covered0,
                id_offset=len(prompts_list),
                policy=policy,
            )
            if res_clusters:
                # Stage residual candidates WITHOUT mutating prompts_list/used_ids until 2nd-pass SAM3 succeeds
                # so a 2nd-pass worker crash NEVER silently falls back to LK under SAM3 provenance!
                staged_used_ids = set(used_ids)
                res_prompts: list[dict[str, Any]] = []
                res_seed_masks: dict[str, np.ndarray] = {}
                for idx_r, cl in enumerate(res_clusters):
                    eid = _sanitize_entity_id(cl["entity_id"], staged_used_ids, len(prompts_list) + idx_r)
                    res_seed_masks[eid] = cl["seed_mask"]
                    res_prompts.append(
                        {
                            "entity_id": eid,
                            "description": cl["description"],
                            "kinematic_type": cl["kinematic_type"],
                            "seed_frame": int(cl["seed_frame"]),
                            "point_uv": cl["point_uv"],
                            "bbox_xyxy": cl["bbox_xyxy"],
                            "part_descriptions": [],
                        }
                    )
                res_json = out / "sam3_prompts_residual.json"
                res_json.write_text(json.dumps({"objects": res_prompts}, indent=2), encoding="utf-8")
                sam3_res_dir = out / "sam3_masks_residual"
                sam3_res_dir.mkdir(parents=True, exist_ok=True)
                cmd_res = [
                    sam3_py,
                    "-B",
                    str(worker_script),
                    "--video",
                    scene_geom.video_path,
                    "--frames-dir",
                    str(frames_dir),
                    "--prompts-json",
                    str(res_json),
                    "--out-dir",
                    str(sam3_res_dir),
                ]
                if recon_cfg.get("sam3_root"):
                    cmd_res.extend(["--sam3-root", str(recon_cfg["sam3_root"])])
                if recon_cfg.get("sam3_checkpoint"):
                    cmd_res.extend(["--sam3-checkpoint", str(recon_cfg["sam3_checkpoint"])])
                proc_res = subprocess.run(cmd_res, capture_output=True, text=True, timeout=600)
                if proc_res.returncode == 0 and (sam3_res_dir / "SAM3_RESULT.json").is_file():
                    res_doc = json.loads((sam3_res_dir / "SAM3_RESULT.json").read_text(encoding="utf-8"))
                    res_rows_by_id = {row["entity_id"]: row for row in (res_doc.get("objects") or [])}
                    accepted_ids: list[str] = []
                    for pr_r in res_prompts:
                        eid_r = pr_r["entity_id"]
                        if eid_r in res_rows_by_id:
                            sam3_by_id[eid_r] = res_rows_by_id[eid_r]
                            seed_masks_by_id[eid_r] = res_seed_masks[eid_r]
                            used_ids.add(eid_r)
                            pr_r_copy = dict(pr_r)
                            pr_r_copy["pass_idx"] = 2
                            prompts_list.append(pr_r_copy)
                            accepted_ids.append(eid_r)
                    if accepted_ids:
                        notes.append(f"residual_support_pass_discovered:{accepted_ids}")
                    else:
                        notes.append("residual_support_pass_returned_empty")
                else:
                    notes.append(f"residual_support_pass_failed:exit_{proc_res.returncode}")

    raw_candidates: list[dict[str, Any]] = []
    for orig_idx, pr in enumerate(prompts_list):
        eid = pr["entity_id"]
        if eid in sam3_by_id:
            row = sam3_by_id[eid]
            mask_npz = Path(row["mask_npz_path"]).resolve()
            with np.load(mask_npz, allow_pickle=False) as mz:
                masks = np.asarray(mz["masks"], dtype=bool)
                obs = np.asarray(mz["observed_mask"], dtype=bool)
            part_mask_paths = dict(row.get("part_mask_npz_paths") or {})
        else:
            if eid not in seed_masks_by_id:
                raise RuntimeError(
                    f"Explicit object_prompt {eid!r} requires a configured SAM3 worker "
                    f"(deployment['recon']['sam3_python']={sam3_py!r}) because no geometric seed mask exists."
                )
            masks, obs = _propagate_depth_color_masks_fallback(
                frame_paths, depth_maps, K, T_wc, seed_masks_by_id[eid]
            )
            mask_npz = out / f"mask_{eid}.npz"
            np.savez_compressed(mask_npz, masks=masks, observed_mask=obs)
            part_mask_paths = {}

        if masks.shape[0] != n_frames:
            raise ValueError(f"Mask sequence length {masks.shape[0]} for {eid!r} != n_frames {n_frames}")
        if int(masks.sum()) == 0:
            notes.append(f"skipped_empty_mask:{eid}")
            continue
        raw_candidates.append(
            {
                "orig_index": orig_idx,
                "entity_id": eid,
                "prompt": pr,
                "pass_idx": int(pr.get("pass_idx", 1)),
                "masks": masks,
                "obs": obs,
                "mask_npz": mask_npz,
                "mask_modified": False,
                "part_mask_paths": part_mask_paths,
            }
        )

    deduped_candidates, dedup_notes = deduplicate_discovered_mask_candidates(
        raw_candidates,
        depth_maps,
        K,
        T_wc,
        policy=policy,
        is_explicit_prompts=bool(object_prompts),
    )
    notes.extend(dedup_notes)

    raw_disk_mask_paths = {Path(c["mask_npz"]).resolve() for c in raw_candidates if c.get("mask_npz")}
    kept_disk_mask_paths: set[Path] = set()
    compact_idx = 0
    for cand in deduped_candidates:
        pr = cand["prompt"]
        old_eid = str(cand["entity_id"])
        masks = cand["masks"]
        obs = cand["obs"]

        best_f, best_meta = select_fallback_best_frame(masks, obs)
        best_m = masks[best_f]
        if int(best_m.sum()) == 0 or int(np.sum(obs)) == 0:
            notes.append(f"skipped_empty_mask:{old_eid}")
            continue

        if not object_prompts:
            eid = f"object_{compact_idx}"
            desc = (
                f"foreground_object_{compact_idx}"
                if str(pr.get("description") or "").startswith("foreground_object_")
                else str(pr.get("description") or eid)
            )
            if eid != old_eid:
                notes.append(f"renumbered_auto_entity:{old_eid}->{eid}")
            compact_idx += 1
        else:
            eid = old_eid
            desc = str(pr.get("description") or eid)

        mask_npz = Path(cand["mask_npz"]).resolve()
        part_mask_paths = dict(cand.get("part_mask_paths") or {})
        if cand.get("mask_modified") or (eid != old_eid):
            mask_npz = (out / f"mask_{eid}.npz").resolve()
            np.savez_compressed(mask_npz, masks=masks, observed_mask=obs)
        kept_disk_mask_paths.add(mask_npz)

        notes.append(
            f"frame_selector:{eid}:f{best_f}:source=fallback_deterministic:"
            f"basis={best_meta.get('basis')}:area={best_meta.get('selected_area_px')}"
        )

        ys, xs = np.where(best_m)
        bbox = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]
        cutout_p = export_rgba_cutout(frame_paths[best_f], best_m, out / f"cutout_{eid}.png")

        part_cutouts: dict[str, str] = {}
        part_best_frames: dict[str, int] = {}
        for pname, pm_path in part_mask_paths.items():
            with np.load(pm_path, allow_pickle=False) as pmz:
                pmasks = np.asarray(pmz["masks"], dtype=bool)
                pobs = np.asarray(pmz["observed_mask"], dtype=bool) if "observed_mask" in pmz else None
            pbest, pmeta = select_fallback_best_frame(pmasks, pobs)
            if int(pmasks[pbest].sum()) > 0:
                pcut = export_rgba_cutout(frame_paths[pbest], pmasks[pbest], out / f"cutout_{eid}_{pname}.png")
                part_cutouts[pname] = str(pcut)
                part_best_frames[pname] = int(pbest)
                notes.append(
                    f"frame_selector:{eid}::{pname}:f{pbest}:source=fallback_deterministic:"
                    f"basis={pmeta.get('basis')}:area={pmeta.get('selected_area_px')}"
                )

        discovered.append(
            DiscoveredObject(
                entity_id=eid,
                description=desc,
                kinematic_type=pr["kinematic_type"],
                mask_npz_path=str(mask_npz),
                best_frame_idx=best_f,
                cutout_rgba_path=str(cutout_p),
                bbox_xyxy=bbox,
                observed_frame_count=int(np.sum(obs)),
                part_descriptions=list(pr.get("part_descriptions") or []),
                part_mask_npz_paths=part_mask_paths,
                part_cutout_rgba_paths=part_cutouts,
                part_best_frame_indices=part_best_frames,
            )
        )

    # Clean up orphaned mask_*.npz files left behind by dropped/renumbered auto-discovery candidates
    for orphan_p in raw_disk_mask_paths - kept_disk_mask_paths:
        try:
            if orphan_p.is_file() and orphan_p.parent == out.resolve():
                orphan_p.unlink()
        except OSError:
            pass

    if not discovered:
        raise RuntimeError(
            f"Stage B object discovery produced 0 non-empty objects across {n_frames} frames (notes={notes})"
        )

    art = ObjectDiscoveryArtifact(
        objects=discovered,
        hand_sides=list(hand_sides) if hand_sides else [],
        discovery_backend=discovery_backend,
        segmentation_backend=segmentation_backend,
        notes=notes,
    )
    (out / "OBJECT_DISCOVERY.json").write_text(json.dumps(art.to_dict(), indent=2) + "\n", encoding="utf-8")

    # Always render compact contact sheets + manifest so inline VLM or remote host can visually select best frames
    # and perform topology-aware geometry routing (parametric_blender vs neural_3d) with 3D PCA scale anchors.
    fs_manifest = build_object_contact_sheets(
        discovery=art,
        frame_paths=frame_paths,
        discovery_dir=out,
        depth_maps=depth_maps,
        K=K,
        T_wc=T_wc,
        policy=policy,
    )

    if (
        bool(policy.frame_selector_vlm_enabled)
        and not skip_inline_vlm
        and (vlm_runner is not None or vlm_config is not None)
    ):
        vlm_res = select_best_frames_with_vlm(
            fs_manifest,
            policy=policy,
            vlm_config=vlm_config,
            vlm_runner=vlm_runner,
        )
        art = apply_best_frame_overrides(
            discovery_dir=out,
            frame_paths=frame_paths,
            selections_doc=vlm_res,
            discovery=art,
        )

    return art
