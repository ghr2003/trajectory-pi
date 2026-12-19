"""Non-anatomical kinematic contact-zone visual anchor overlay for sim-only oblique tiles.

Design invariants:
- Strictly read-only on MuJoCo `MjModel`/`MjData`; NEVER touches Real RGB panels.
- Zero anatomical / hardware / object nouns: markers use opaque letter codes
  (`a`, `b`, `c`, ...) derived directly from the verifier's anonymized `region_map`
  (`contact_zone_a`, `contact_zone_b`, ...) so the blind VLM can visually map
  each simulated chain to its exact row in `contact_load_distribution` and
  `embodiment_proportions`.
- Uses exact MuJoCo free-camera geometry (`lookat`, `distance`, `azimuth`,
  `elevation`, `model.vis.global_.fovy`) matching `mujoco.Renderer`.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# High-contrast colorblind-friendly palette indexed by articulated zone order (a, b, c, d, e, ...).
_MARKER_PALETTE: tuple[tuple[int, int, int], ...] = (
    (255, 90, 90),    # a (coral red)
    (70, 220, 120),   # b (vivid green)
    (80, 185, 255),   # c (sky blue)
    (255, 200, 60),   # d (amber)
    (220, 125, 255),  # e (violet)
    (255, 145, 70),   # f (orange)
    (120, 235, 225),  # g (cyan)
)


def _free_camera_frame(
    lookat: Sequence[float],
    distance: float,
    azimuth_deg: float,
    elevation_deg: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact MuJoCo free-camera `(cam_pos, right, up, forward)` in world frame.

    Matches MuJoCo's `mjv_updateCamera` spherical convention:
    - `azimuth` in degrees around world +Z (0 looks from -X toward +X? Wait:
      in MuJoCo `cam_pos = lookat - distance * forward`, where
      `forward = [cos(el)*cos(az), cos(el)*sin(az), sin(el)]`).
    """
    la = np.asarray(lookat, dtype=np.float64).reshape(3)
    dist = max(0.05, float(distance))
    az = math.radians(float(azimuth_deg))
    el = math.radians(float(elevation_deg))
    ca, sa = math.cos(az), math.sin(az)
    ce, se = math.cos(el), math.sin(el)
    forward = np.array([ce * ca, ce * sa, se], dtype=np.float64)
    cam_pos = la - dist * forward
    # MuJoCo camera up vector in spherical coordinates (tangent increasing elevation):
    up = np.array([-se * ca, -se * sa, ce], dtype=np.float64)
    right = np.cross(forward, up)
    rn = float(np.linalg.norm(right))
    if rn > 1e-12:
        right = right / rn
    up = np.cross(right, forward)
    return cam_pos, right, up, forward


def project_world_point_free_camera(
    point_world: Sequence[float],
    *,
    lookat: Sequence[float],
    distance: float,
    azimuth: float,
    elevation: float,
    fovy_deg: float,
    out_wh: tuple[int, int],
) -> tuple[float, float, float] | None:
    """Project a 3D world point to `(u_px, v_px, depth_m)` in a MuJoCo free-camera image."""
    w, h = int(out_wh[0]), int(out_wh[1])
    if w <= 0 or h <= 0:
        return None
    p = np.asarray(point_world, dtype=np.float64).reshape(3)
    if not np.all(np.isfinite(p)):
        return None
    cam_pos, right, up, forward = _free_camera_frame(lookat, distance, azimuth, elevation)
    rel = p - cam_pos
    depth = float(np.dot(rel, forward))
    if depth <= 1e-4:
        return None
    fovy = math.radians(max(1.0, min(170.0, float(fovy_deg))))
    fy = 0.5 * float(h) / math.tan(0.5 * fovy)
    fx = fy  # MuJoCo uses square pixels
    u = 0.5 * float(w - 1) + fx * (float(np.dot(rel, right)) / depth)
    v = 0.5 * float(h - 1) - fy * (float(np.dot(rel, up)) / depth)
    if not (math.isfinite(u) and math.isfinite(v)):
        return None
    return u, v, depth


def resolve_zone_distal_bodies(
    model: mujoco.MjModel,
    embodiment_spec: Mapping[str, Any] | None,
    region_map: Mapping[str, str] | None,
    *,
    sides: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Resolve distal MuJoCo body ids for articulated `contact_zone_*` entries (zero anatomy words)."""
    hands_raw = (embodiment_spec or {}).get("hands") if isinstance(embodiment_spec, Mapping) else None
    if not isinstance(hands_raw, Mapping) or not hands_raw:
        return []
    rmap = dict(region_map or {})
    rmap_lower = {str(k).lower(): str(v) for k, v in rmap.items()}
    allowed_sides = {str(s) for s in sides} if sides else None
    resolved: list[dict[str, Any]] = []
    for side_key, hand_cfg in hands_raw.items():
        side = str(side_key)
        if allowed_sides is not None and side not in allowed_sides:
            continue
        surfaces = hand_cfg.get("contact_surfaces") if isinstance(hand_cfg, Mapping) else None
        if not isinstance(surfaces, Mapping):
            continue
        for raw_k, surf in surfaces.items():
            if not isinstance(surf, Mapping):
                continue
            rk = str(raw_k)
            anon_k = str(rmap.get(rk) or rmap_lower.get(rk.lower()) or "").strip()
            if not anon_k or anon_k == "contact_zone_base" or not anon_k.startswith("contact_zone_"):
                continue
            body_name = str(surf.get("body") or "").strip()
            if not body_name:
                continue
            bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name))
            if bid < 0:
                continue
            suffix = anon_k.removeprefix("contact_zone_")
            marker_code = suffix.upper()[:2]
            resolved.append(
                {
                    "side": side,
                    "zone_id": anon_k,
                    "marker_code": marker_code,
                    "body_id": bid,
                }
            )
    return resolved


def annotate_oblique_zone_markers(
    image: Image.Image,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    lookat: Sequence[float],
    distance: float,
    azimuth: float,
    elevation: float,
    embodiment_spec: Mapping[str, Any] | None,
    region_map: Mapping[str, str] | None,
    focus_sides: Sequence[str] | None = None,
) -> Image.Image:
    """Overlay compact opaque letter markers (`A`, `B`, `C`, ...) onto a sim-only oblique tile.

    Never mutates the input image or MuJoCo state. Returns a copy with clean non-overlapping
    circular markers and a compact legend bar along the bottom edge.
    """
    entries = resolve_zone_distal_bodies(model, embodiment_spec, region_map, sides=focus_sides)
    if not entries:
        return image

    out = image.copy()
    w, h = out.size
    fovy = float(getattr(model.vis.global_, "fovy", 45.0) or 45.0)
    multi_side = len({e["side"] for e in entries}) > 1

    # Stable color assignment by sorted unique zone_id so 'A' always gets palette[0], etc.
    unique_zones = sorted({e["zone_id"] for e in entries})
    zone_color = {
        zid: _MARKER_PALETTE[idx % len(_MARKER_PALETTE)]
        for idx, zid in enumerate(unique_zones)
    }

    # Build compact, non-truncating legend lines upfront so badges never overlap the bottom legend bar.
    def _format_legend_lines(zones: Sequence[str], *, is_multi_side: bool, max_chars: int) -> list[str]:
        suffixes = [z.removeprefix("contact_zone_") for z in zones]
        is_contiguous_alpha = (
            len(suffixes) >= 2
            and all(len(s) == 1 and s.isalpha() and s.islower() for s in suffixes)
            and all(ord(suffixes[i + 1]) == ord(suffixes[i]) + 1 for i in range(len(suffixes) - 1))
        )
        side_note = " (L/R=side)" if is_multi_side else ""
        if is_contiguous_alpha:
            lo, hi = suffixes[0], suffixes[-1]
            compact = f"Zones(sim): {lo.upper()}..{hi.upper()}=contact_zone_{lo}..{hi}{side_note}"
            if len(compact) <= max_chars:
                return [compact]
        parts = [f"{s.upper()}={z}" for s, z in zip(suffixes, zones)]
        if side_note:
            parts.append("L/R=side")
        lines: list[str] = []
        cur = "Zones(sim):"
        for p in parts:
            cand = f"{cur} {p}" if cur else p
            if len(cand) <= max_chars or cur in ("", "Zones(sim):"):
                cur = cand
            else:
                lines.append(cur)
                cur = f"  {p}"
        if cur:
            lines.append(cur)
        return lines

    max_legend_chars = max(20, (w - 8) // 6)
    legend_lines = _format_legend_lines(unique_zones, is_multi_side=multi_side, max_chars=max_legend_chars)
    bar_h = min(max(15, 13 * len(legend_lines) + 4), max(15, h // 3))

    projected: list[dict[str, Any]] = []
    for e in entries:
        pt = np.asarray(data.xpos[int(e["body_id"])], dtype=np.float64)
        proj = project_world_point_free_camera(
            pt,
            lookat=lookat,
            distance=distance,
            azimuth=azimuth,
            elevation=elevation,
            fovy_deg=fovy,
            out_wh=(w, h),
        )
        if proj is None:
            continue
        u, v, depth = proj
        if not (4.0 <= u <= w - 4.0 and 4.0 <= v <= h - bar_h - 3.0):
            continue
        side_prefix = str(e.get("side") or "")[:1].upper()
        lbl = f"{side_prefix}{e['marker_code']}" if (multi_side and side_prefix) else e["marker_code"]
        projected.append(
            {
                "u": u,
                "v": v,
                "depth": depth,
                "label": lbl,
                "zone_id": e["zone_id"],
                "color": zone_color[e["zone_id"]],
            }
        )

    if not projected:
        return out

    # Draw far-to-near and gently separate overlapping badges with a thin leader line.
    projected.sort(key=lambda item: -item["depth"])
    placed_centers: list[tuple[float, float]] = []
    draw = ImageDraw.Draw(out)
    font = ImageFont.load_default()
    badge_r = 7 if not multi_side else 9

    for item in projected:
        ux, vy = float(item["u"]), float(item["v"])
        bx, by = ux, vy
        for attempt in range(8):
            if all(math.hypot(bx - px, by - py) >= 2.0 * badge_r + 2.0 for px, py in placed_centers):
                break
            ang = attempt * (math.pi / 4.0)
            rad = (2.0 * badge_r + 4.0) * (1.0 + 0.4 * (attempt // 4))
            bx = max(badge_r + 2.0, min(w - badge_r - 2.0, ux + rad * math.cos(ang)))
            by = max(badge_r + 2.0, min(h - bar_h - 3.0 - badge_r, vy + rad * math.sin(ang)))
        placed_centers.append((bx, by))
        col = item["color"]
        if math.hypot(bx - ux, by - vy) > 2.0:
            draw.line([(ux, vy), (bx, by)], fill=col, width=1)
            draw.ellipse([ux - 2, vy - 2, ux + 2, vy + 2], fill=col, outline=(12, 14, 18))
        draw.ellipse(
            [bx - badge_r, by - badge_r, bx + badge_r, by + badge_r],
            fill=(16, 18, 24),
            outline=col,
            width=2,
        )
        txt = str(item["label"])
        tw = len(txt) * 6
        draw.text((bx - tw / 2.0, by - 5.0), txt, fill=col, font=font)

    # Compact non-truncating bottom legend bar mapping opaque marker codes to contact_zone_* IDs.
    draw.rectangle([0, h - bar_h, w - 1, h - 1], fill=(14, 16, 22))
    for li, line_txt in enumerate(legend_lines):
        draw.text((4, h - bar_h + 2 + li * 13), line_txt, fill=(215, 222, 236), font=font)
    return out


__all__ = [
    "annotate_oblique_zone_markers",
    "project_world_point_free_camera",
    "resolve_zone_distal_bodies",
]
