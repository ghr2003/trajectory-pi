"""Stage-C VLM visual asset audit & sandboxed Blender 4.5 rebuild (SSOT).

Detects single-image 3D generation hallucinations (e.g., turning a flat hollow tape roll into a
5:1 solid tube, sealing an open container, or inventing impossible aspect ratios) BEFORE Stage-D
6-DoF pose tracking so downstream tracking, contact alignment, and Stage-F verification start from
physically faithful 3D geometry.

Hard locks & invariants:
  - CAD / Track-1 Mocap hard lock: ``supplied_cad_mesh`` and ``mocap`` assets are NEVER audited for
    rebuild and NEVER passed to Blender.
  - Zero-GL rendering: renders 4-panel visual audit cards (RGB cutout + 3 shaded mesh views with
    exact metric mesh extents vs observed 3D point-cloud PCA extents) using pure NumPy + Pillow.
  - Zero-secret remote portability: emits ``stage_c_assets/asset_audit/ASSET_AUDIT_MANIFEST.json``
    and compact JPEG cards so either inline VLM or local Mac Codex orchestration
    (``cli/pass1_remote_host.py``) can run 1 batched VLM audit across all generated objects.
  - Strictly fail-closed: any VLM unavailability, malformed JSON, AST violation, Blender failure,
    or mesh hygiene failure keeps the original Stage-C asset untouched and logs an honest note.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from pass1.intake.policy import DEFAULT_RECON_POLICY, ReconPolicyConfig
from pass1.recon.blender_mesh_editor import (
    BlenderMeshEditError,
    BlenderScriptSecurityError,
    audit_blender_script_ast,
    run_blender_mesh_edit,
)
from pass1.recon.contracts import BuiltObjectAsset, ObjectDiscoveryArtifact, SceneGeometryArtifact
from pass1.recon.frame_selector import (
    _assert_within_dir,
    _load_ui_font,
    _make_checkerboard,
    _safe_filename_token,
    _sanitize_json_value,
    _validate_remote_contained_posix_file,
    _write_json_atomic,
    validate_remote_manifest_path,
)
from pass1.recon.scene_geometry import compute_observed_cloud_and_pca, compute_observed_cloud_pca_extents
from verifier.llm_bridge_client import (
    check_vlm_availability,
    extract_json_object,
    invoke_vlm_request,
)
from verifier.provider_auth import DEFAULT_PROVIDER, normalize_provider, resolve_codex_credential_path

ASSET_AUDIT_MANIFEST_SCHEMA = "pass1.recon.asset_audit_manifest.v1"
ASSET_AUDIT_RESULT_SCHEMA = "pass1.recon.asset_audit_result.v1"
VALID_AUDIT_ACTIONS: frozenset[str] = frozenset(
    {"accept", "refine_in_blender", "rebuild_with_blender", "escalate_to_neural_3d"}
)
_VALID_CARD_EXTS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".webp"})
_UNSET: Any = object()


def _resolve_trusted_cutout_path(
    raw_path: Any,
    *,
    trusted_roots: Sequence[Path],
) -> Path | None:
    """Validate cutout image path is an existing image strictly inside trusted Pass-1 stage directories."""
    if not isinstance(raw_path, (str, Path)):
        return None
    raw_s = str(raw_path).strip()
    if not raw_s or any(ord(c) < 32 or ord(c) == 127 for c in raw_s):
        return None
    cand = Path(raw_s).resolve()
    if cand.suffix.lower() not in _VALID_CARD_EXTS or not cand.is_file():
        return None
    for root in trusted_roots:
        try:
            _assert_within_dir(cand, root, label="cutout_path")
            return cand
        except ValueError:
            continue
    return None


def _parse_optional_pca_extents(raw: Any) -> list[float] | None:
    """Return [major, mid, minor] if valid positive finite 3-vector (non-bool), else None."""
    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        return None
    out: list[float] = []
    for x in raw:
        if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating)):
            return None
        fv = float(x)
        if not math.isfinite(fv) or fv <= 1e-4:
            return None
        out.append(fv)
    return out


def _unique_audit_asset_token(entity_id: str, used_tokens: set[str]) -> str:
    """Collision-free single-segment directory/file token for rebuilt Stage-C assets."""
    base = _safe_filename_token(entity_id)
    needs_disambig = (entity_id != base) or (base == "asset_audit") or (base in used_tokens)
    if not needs_disambig:
        used_tokens.add(base)
        return base
    digest = hashlib.sha256(entity_id.encode("utf-8")).hexdigest()[:8]
    prefix = f"obj_{base}" if base == "asset_audit" else base
    cand = f"{prefix}_{digest}"
    suffix = 1
    while cand in used_tokens or cand == "asset_audit":
        cand = f"{prefix}_{digest}_{suffix}"
        suffix += 1
    used_tokens.add(cand)
    return cand

# Pure visual layout dimensions for audit cards (not physical thresholds).
_CARD_PANEL_PX = 256
_CARD_HEADER_H = 54
_CARD_SUBLABEL_H = 24
_CARD_GAP_PX = 6

ASSET_AUDITOR_SYSTEM_PROMPT = """\
You are a 3D robotics geometry auditor inspecting Stage-C 3D meshes (from EITHER the `parametric_blender_created` channel OR the `neural_3d` channel such as `hunyuan3d21_generated`) BEFORE 6-DoF pose tracking and MuJoCo physics simulation.

Attached images:
- If a scene overview image (`scene_context_f0.jpg`) is attached FIRST, it shows the real global workspace at t=0 so you can verify relative object scales, cross-object pairing/fit, and true symmetric shapes behind minor finger occlusion.
- Each subsequent 4-panel image corresponds in exact order to ONE auditable object (`entity_id`):
  - Panel 1 (leftmost): Stage-B RGBA cutout from the real RGB video on a checkerboard background.
  - Panels 2, 3, 4: Three true-scale shaded 3D views (Iso 3/4, Top XY, Side XZ — all sharing one uniform metric scale) of the current 3D mesh.
  - Top banner: `mesh_source` (channel that built this mesh), exact mesh extents `mesh_ext_sorted=[major,mid,minor]cm`, and real observed 3D depth point-cloud PCA principal extents `obs_3d_pca=[major,mid,minor]cm`.

Audit EVERY listed `entity_id` against four general 3D fidelity criteria:
1. **3-axis metric proportion fidelity**: Compare all three sorted axes of `mesh_ext_sorted` against `obs_3d_pca` AND visual aspect ratio (note: single-view depth PCA can overestimate the minor thickness of thin flat slabs/plates/boards). Flag severe distortion on ANY axis.
2. **True 3D topology, resting stability & cavities/openings**: Check whether visible through-holes, hollow interiors, open container cavities, and flat resting bottoms are preserved rather than sealed solid, collapsed, or bulging underneath.
3. **Organic silhouette fidelity**: If a `parametric_blender_created` mesh looks overly blocky/simplified compared to an irregular/organic real object silhouette in the RGB cutout (which would hurt 6-DoF pose tracking), escalate it to neural 3D instead of forcing crude primitives.
4. **Cross-object workspace coherence**: Use the global scene overview and full workspace object table to verify relative proportions and functional fit between interacting objects.

Choose one of 4 orthogonal actions per `entity_id` so neural 3D and Blender play to their strengths:
- `"accept"` (**DEFAULT**): Shape, 3-axis proportions, resting face, and cavity/opening topology match the RGB cutout and `obs_3d_pca`. Do NOT needlessly modify a good mesh.
- `"refine_in_blender"` (**Neural外形 + Blender物理精修**): Best for `neural_3d` meshes whose organic silhouette/upper profile is GOOD, but whose resting base bulges/tilts, has minor floating debris, or needs clean principal-axis alignment / gentle local cavity trim. Read the existing mesh via `bm.from_mesh(obj.data)` and refine it IN PLACE — preserving the organic neural contour instead of wiping it!
- `"rebuild_with_blender"`: Use when the mesh has severe wrong topology (e.g. hollow ring turned into a solid rod, sealed box, or a `parametric_blender_created` mesh with wrong dimensions/wall thickness) and can be cleanly constructed as a watertight parametric mesh.
- `"escalate_to_neural_3d"` (**ONLY valid when `mesh_source == "parametric_blender_created"`**): Use when the initial parametric mesh underestimated organic/freeform curvature and the object genuinely needs neural 3D reconstruction (`bpy_script` MUST be `null`).

When outputting `"refine_in_blender"` or `"rebuild_with_blender"`, write clean headless Blender 4.5 Python code in `bpy_script` satisfying this STRICT AST SANDBOX:
- Allowed imports ONLY: `bpy`, `bmesh`, `math`, `mathutils`, `numpy`. NO `os`, `sys`, `open`, `bpy.ops.wm`, `getattr`, dunders, or numpy file I/O.
- Use explicit for-loops or list comprehensions (`[v.co.z for v in bm.verts]`); NO generator expressions (`min(v.co.z for v in bm.verts)`), `yield`, `async`, or `match/case`.
- Define `def edit_mesh(obj):` centered around `(0, 0, 0)`, strictly watertight 2-manifold (`<= 8000` triangles), outward normals via `bmesh.ops.recalc_face_normals(bm, faces=bm.faces)`, `bm.to_mesh(obj.data)`, `bm.free()`, `obj.data.update()`.

Return ONLY one valid JSON object matching this exact schema:
{
  "decisions": {
    "<entity_id>": {
      "action": "accept" | "refine_in_blender" | "rebuild_with_blender" | "escalate_to_neural_3d",
      "reason": "<1-2 concise sentences citing visual cutout, 3D views, mesh_source, and obs_3d_pca>",
      "bpy_script": null | "<python source defining def edit_mesh(obj):>"
    }
  }
}
"""


def _render_mesh_view(
    mesh: trimesh.Trimesh,
    *,
    azim_deg: float,
    elev_deg: float,
    size: int = _CARD_PANEL_PX,
) -> Image.Image:
    """Fast dependency-free orthographic shaded 3D mesh preview (painter's algorithm + Lambertian shading)."""
    img = Image.new("RGB", (size, size), (242, 245, 249))
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if len(verts) < 3 or len(faces) == 0:
        return img

    # Center and normalize into [-1, 1] cube
    lo = verts.min(axis=0)
    hi = verts.max(axis=0)
    center = 0.5 * (lo + hi)
    span = max(float(np.max(hi - lo)), 1e-6)
    vn = (verts - center[None, :]) / (0.5 * span)

    # Camera basis from azimuth (around Z) & elevation (above XY plane)
    az = math.radians(float(azim_deg))
    el = math.radians(float(elev_deg))
    cam_dir = np.array(
        [math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)],
        dtype=np.float64,
    )
    up_ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(cam_dir, up_ref))) > 0.98:
        up_ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    right = np.cross(up_ref, cam_dir)
    right /= max(float(np.linalg.norm(right)), 1e-12)
    up = np.cross(cam_dir, right)
    up /= max(float(np.linalg.norm(up)), 1e-12)

    # Project vertices to camera frame: x=right, y=up, z=towards camera
    vx = vn @ right
    vy = vn @ up
    vz = vn @ cam_dir

    # Uniform 3D orthographic scale across all 3 views (vn lies in [-1, 1]^3, max rotated radius <= sqrt(3)):
    # preserves exact relative proportions between views without deceptive per-view zooming on thin cross-sections.
    max_proj_r = max(1.0, float(np.max(np.abs(vx))), float(np.max(np.abs(vy))))
    scale = (0.42 * float(size)) / max_proj_r
    sx = 0.5 * float(size) + vx * scale
    sy = 0.5 * float(size) - vy * scale

    # Face geometry in camera space
    f0, f1, f2 = faces[:, 0], faces[:, 1], faces[:, 2]
    p0 = np.stack([vx[f0], vy[f0], vz[f0]], axis=-1)
    p1 = np.stack([vx[f1], vy[f1], vz[f1]], axis=-1)
    p2 = np.stack([vx[f2], vy[f2], vz[f2]], axis=-1)
    nrm = np.cross(p1 - p0, p2 - p0)
    nlen = np.linalg.norm(nrm, axis=-1, keepdims=True)
    valid = nlen[:, 0] > 1e-10
    if not np.any(valid):
        return img

    f0, f1, f2 = f0[valid], f1[valid], f2[valid]
    nrm = nrm[valid] / nlen[valid]
    z_mean = (vz[f0] + vz[f1] + vz[f2]) / 3.0

    # Keep front-facing triangles (or two-sided absolute dot if normals inverted)
    front = nrm[:, 2] >= -0.05
    if int(np.sum(front)) >= 4:
        f0, f1, f2 = f0[front], f1[front], f2[front]
        nrm = nrm[front]
        z_mean = z_mean[front]

    # Sort back-to-front (ascending vz since +vz points toward camera)
    order = np.argsort(z_mean, kind="mergesort")
    f0, f1, f2 = f0[order], f1[order], f2[order]
    nrm = nrm[order]

    # Soft studio key + fill directional lighting in camera space
    light1 = np.array([0.42, 0.48, 0.77], dtype=np.float64)
    light2 = np.array([-0.55, -0.25, 0.80], dtype=np.float64)
    diff1 = np.maximum(0.0, np.abs(nrm @ light1))
    diff2 = np.maximum(0.0, np.abs(nrm @ light2))
    shade = np.clip(0.24 + 0.58 * diff1 + 0.22 * diff2, 0.0, 1.0)
    # Cool steel-blue tint with crisp contrast against white background
    r_col = (58.0 + 142.0 * shade).astype(np.uint8)
    g_col = (118.0 + 115.0 * shade).astype(np.uint8)
    b_col = (182.0 + 68.0 * shade).astype(np.uint8)

    draw = ImageDraw.Draw(img)
    sx_l = sx.tolist()
    sy_l = sy.tolist()
    f0_l, f1_l, f2_l = f0.tolist(), f1.tolist(), f2.tolist()
    r_l, g_l, b_l = r_col.tolist(), g_col.tolist(), b_col.tolist()
    for i in range(len(f0_l)):
        a, b, c = f0_l[i], f1_l[i], f2_l[i]
        draw.polygon(
            [(sx_l[a], sy_l[a]), (sx_l[b], sy_l[b]), (sx_l[c], sy_l[c])],
            fill=(r_l[i], g_l[i], b_l[i]),
        )
    return img


def _render_cutout_panel(cutout_path: Path, *, size: int = _CARD_PANEL_PX) -> Image.Image:
    chk = _make_checkerboard(size, size)
    if not cutout_path.is_file():
        return Image.fromarray(chk, mode="RGB")
    rgba = Image.open(cutout_path).convert("RGBA")
    rgba_rs = rgba.resize((size, size), Image.Resampling.BILINEAR)
    arr = np.asarray(rgba_rs, dtype=np.uint8)
    alpha = arr[:, :, 3:4].astype(np.float32) / 255.0
    comp = (arr[:, :, :3].astype(np.float32) * alpha + chk.astype(np.float32) * (1.0 - alpha)).clip(0, 255).astype(np.uint8)
    return Image.fromarray(comp, mode="RGB")


def _render_asset_audit_card(
    *,
    entity_id: str,
    description: str,
    cutout_path: Path,
    mesh: trimesh.Trimesh,
    mesh_extents_m: Sequence[float],
    obs_pca_extents_m: Sequence[float] | None,
    out_path: Path,
    mesh_source: str = "",
) -> Path:
    panel = _CARD_PANEL_PX
    gap = _CARD_GAP_PX
    w = 4 * panel + 5 * gap
    h = _CARD_HEADER_H + _CARD_SUBLABEL_H + panel + 2 * gap

    canvas = Image.new("RGB", (w, h), (16, 20, 26))
    draw = ImageDraw.Draw(canvas)
    title_font = _load_ui_font(16)
    sub_font = _load_ui_font(14)

    mesh_cm = [round(float(x) * 100.0, 1) for x in mesh_extents_m]
    sorted_mesh_cm = sorted(mesh_cm, reverse=True)
    obs_str = (
        f"obs_3d_pca={[round(float(x) * 100.0, 1) for x in obs_pca_extents_m]}cm"
        if obs_pca_extents_m
        else "obs_3d_pca=unavailable"
    )
    src_tag = f" | src={mesh_source}" if mesh_source else ""
    line1 = f"entity={entity_id}{src_tag} | desc={description[:48]}"
    line2 = f"mesh_ext_sorted={sorted_mesh_cm}cm (raw={mesh_cm}cm) | {obs_str}"
    draw.text((gap, 6), line1, fill=(255, 255, 255), font=title_font)
    draw.text((gap, 28), line2, fill=(140, 230, 255), font=sub_font)

    panels = [
        ("1. RGB Cutout", _render_cutout_panel(cutout_path, size=panel)),
        ("2. Mesh Iso 3/4", _render_mesh_view(mesh, azim_deg=38.0, elev_deg=28.0, size=panel)),
        ("3. Mesh Top (XY)", _render_mesh_view(mesh, azim_deg=0.0, elev_deg=82.0, size=panel)),
        ("4. Mesh Side (XZ)", _render_mesh_view(mesh, azim_deg=90.0, elev_deg=8.0, size=panel)),
    ]
    y_lbl = _CARD_HEADER_H + gap
    y_img = y_lbl + _CARD_SUBLABEL_H
    for idx, (lbl, pim) in enumerate(panels):
        x0 = gap + idx * (panel + gap)
        draw.rectangle([x0, y_lbl, x0 + panel - 1, y_img - 1], fill=(28, 34, 44))
        draw.text((x0 + 6, y_lbl + 4), lbl, fill=(235, 240, 246), font=sub_font)
        canvas.paste(pim, (x0, y_img))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(f".{out_path.stem}.tmp.jpg")
    canvas.save(tmp, format="JPEG", quality=90, optimize=True)
    tmp.replace(out_path)
    return out_path


def build_asset_audit_cards(
    *,
    scene_geom: SceneGeometryArtifact,
    discovery: ObjectDiscoveryArtifact,
    assets: Sequence[BuiltObjectAsset],
    assets_dir: str | Path,
    policy: ReconPolicyConfig = DEFAULT_RECON_POLICY,
) -> dict[str, Any]:
    """Render 4-panel visual audit cards for all non-CAD Stage-C assets and write ASSET_AUDIT_MANIFEST.json."""
    adir = Path(assets_dir).resolve()
    audit_dir = adir / "asset_audit"
    audit_dir.mkdir(parents=True, exist_ok=True)

    disc_by_id = {o.entity_id: o for o in discovery.objects}
    K = np.asarray(scene_geom.K, dtype=np.float64)
    depth_maps: np.ndarray | None = None
    T_wc: np.ndarray | None = None
    if Path(scene_geom.depth_maps_npz).is_file() and Path(scene_geom.T_world_camera_npz).is_file():
        with np.load(scene_geom.depth_maps_npz, allow_pickle=False) as dz:
            depth_maps = np.asarray(dz["depth_m"], dtype=np.float64)
        with np.load(scene_geom.T_world_camera_npz, allow_pickle=False) as cz:
            T_wc = np.asarray(cz["T_world_camera"], dtype=np.float64)

    targets: list[dict[str, Any]] = []
    skipped_cad: list[str] = []
    scene_objects_summary: list[dict[str, Any]] = []
    for asset in assets:
        eid = asset.entity_id
        disc = disc_by_id.get(eid)
        desc = disc.description if disc else eid
        mesh_p = Path(asset.mesh_path).resolve()
        obs_pca: list[float] | None = None
        if disc is not None and depth_maps is not None and T_wc is not None and Path(disc.mask_npz_path).is_file():
            f_best = int(disc.best_frame_idx)
            with np.load(disc.mask_npz_path, allow_pickle=False) as mz:
                masks = np.asarray(mz["masks"], dtype=bool)
            if 0 <= f_best < len(masks) and f_best < len(depth_maps) and f_best < len(T_wc):
                obs_pca = compute_observed_cloud_pca_extents(
                    depth_map=depth_maps[f_best],
                    K=K,
                    T_wc=T_wc[f_best],
                    mask=masks[f_best],
                    policy=policy,
                )

        if asset.mesh_source == "supplied_cad_mesh":
            skipped_cad.append(eid)
            scene_objects_summary.append(
                {
                    "entity_id": eid,
                    "description": desc,
                    "mesh_source": asset.mesh_source,
                    "mesh_extents_sorted_m": sorted([round(float(x), 4) for x in asset.bbox_extents_m], reverse=True),
                    "observed_cloud_pca_extents_m": obs_pca,
                    "auditable": False,
                }
            )
            continue
        if not mesh_p.is_file():
            continue
        mesh = trimesh.load(str(mesh_p), force="mesh", process=False)
        if isinstance(mesh, trimesh.Scene):
            mesh = trimesh.util.concatenate(list(mesh.geometry.values()))
        mesh_ext = (np.asarray(mesh.bounds[1], dtype=np.float64) - np.asarray(mesh.bounds[0], dtype=np.float64)).tolist()
        cutout_p = Path(disc.cutout_rgba_path).resolve() if (disc and disc.cutout_rgba_path) else Path()

        card_p = audit_dir / f"audit_{len(targets):02d}_{_safe_filename_token(eid)}.jpg"
        _render_asset_audit_card(
            entity_id=eid,
            description=desc,
            cutout_path=cutout_p,
            mesh=mesh,
            mesh_extents_m=mesh_ext,
            obs_pca_extents_m=obs_pca,
            out_path=card_p,
            mesh_source=asset.mesh_source,
        )
        sorted_mesh = sorted([round(float(x), 4) for x in mesh_ext], reverse=True)
        scene_objects_summary.append(
            {
                "entity_id": eid,
                "description": desc,
                "mesh_source": asset.mesh_source,
                "mesh_extents_sorted_m": sorted_mesh,
                "observed_cloud_pca_extents_m": obs_pca,
                "auditable": True,
            }
        )
        targets.append(
            {
                "entity_id": eid,
                "description": desc,
                "kinematic_type": asset.kinematic_type,
                "mesh_source": asset.mesh_source,
                "mesh_path": str(mesh_p),
                "cutout_path": str(cutout_p) if cutout_p.is_file() else None,
                "mesh_extents_m": [round(float(x), 4) for x in mesh_ext],
                "mesh_extents_sorted_m": sorted_mesh,
                "observed_cloud_pca_extents_m": obs_pca,
                "watertight": bool(asset.watertight),
                "card_path": str(card_p),
            }
        )

    # Export a compact t=0 global workspace RGB context image when available so VLM can reason about
    # cross-object proportions, functional pairing (e.g., lid-box / cap-bottle), and symmetric profiles.
    scene_context_path: str | None = None
    frames_dir = Path(scene_geom.frames_dir)
    if frames_dir.is_dir():
        frame_files = sorted(frames_dir.glob("*.jpg")) or sorted(frames_dir.glob("*.png"))
        if frame_files:
            ctx_im = Image.open(frame_files[0]).convert("RGB")
            max_side = 960
            cw, ch = ctx_im.size
            if max(cw, ch) > max_side:
                sc = float(max_side) / float(max(cw, ch))
                ctx_im = ctx_im.resize(
                    (max(1, int(round(cw * sc))), max(1, int(round(ch * sc)))),
                    Image.Resampling.BILINEAR,
                )
            ctx_dst = audit_dir / "scene_context_f0.jpg"
            ctx_tmp = ctx_dst.with_name(f".{ctx_dst.stem}.tmp.jpg")
            ctx_im.save(ctx_tmp, format="JPEG", quality=88, optimize=True)
            ctx_tmp.replace(ctx_dst)
            scene_context_path = str(ctx_dst)

    manifest: dict[str, Any] = {
        "schema": ASSET_AUDIT_MANIFEST_SCHEMA,
        "assets_dir": str(adir),
        "scene_context_path": scene_context_path,
        "skipped_cad_entity_ids": skipped_cad,
        "scene_objects_summary": scene_objects_summary,
        "targets": targets,
    }
    _write_json_atomic(audit_dir / "ASSET_AUDIT_MANIFEST.json", manifest)
    return manifest


def build_asset_audit_user_prompt(manifest: Mapping[str, Any], *, has_scene_context_image: bool = False) -> str:
    targets = list(manifest.get("targets") or ())
    scene_summary = list(manifest.get("scene_objects_summary") or ())
    lines: list[str] = []
    if scene_summary:
        lines.append("Full workspace object inventory (for cross-object scale & pairing context):")
        for row in scene_summary:
            lock_tag = " [CAD reference — do not rebuild]" if not row.get("auditable", True) else ""
            lines.append(
                f"  - {row['entity_id']!r} ({row.get('description', '')!r}){lock_tag}: "
                f"mesh_extents_sorted_m={row.get('mesh_extents_sorted_m')} | "
                f"observed_cloud_pca_extents_m={row.get('observed_cloud_pca_extents_m')}"
            )
        lines.append("")

    if has_scene_context_image:
        lines.append("Image 1 is the global t=0 workspace RGB overview (`scene_context_f0.jpg`).")
        lines.append(
            f"Images 2..{len(targets) + 1} correspond in exact order to the {len(targets)} auditable object(s) below:"
        )
    else:
        lines.append(
            f"Audit the {len(targets)} generated 3D asset(s) below. The attached 4-panel images correspond in exact order:"
        )
    lines.append("")
    for idx, t in enumerate(targets, start=1):
        lines.append(
            f"{idx}. entity_id={t['entity_id']!r} | mesh_source={t.get('mesh_source', '')!r} "
            f"| description={t.get('description', '')!r} "
            f"| mesh_extents_sorted_m={t.get('mesh_extents_sorted_m')} "
            f"| observed_cloud_pca_extents_m={t.get('observed_cloud_pca_extents_m')} "
            f"| watertight={t.get('watertight')}"
        )
    lines.append("")
    lines.append(
        "Return ONLY one JSON object with top-level key `decisions` mapping EVERY auditable `entity_id` above to "
        "`{\"action\": \"accept\"|\"refine_in_blender\"|\"rebuild_with_blender\"|\"escalate_to_neural_3d\", "
        "\"reason\": \"...\", \"bpy_script\": null|\"...\"}`."
    )
    return "\n".join(lines)


def _accept_all_audit_result(
    manifest: Mapping[str, Any],
    *,
    status: str,
    reason: str | None = None,
    usage: Mapping[str, Any] | None = None,
    wall_s: float = 0.0,
) -> dict[str, Any]:
    decisions: dict[str, dict[str, Any]] = {}
    for t in manifest.get("targets") or ():
        if not isinstance(t, Mapping):
            continue
        raw_eid = t.get("entity_id")
        if not isinstance(raw_eid, str) or not raw_eid.strip():
            continue
        decisions[raw_eid] = {
            "action": "accept",
            "reason": f"default_accept:{reason or status}",
            "bpy_script": None,
            "source": "fallback_accept",
        }
    return {
        "schema": ASSET_AUDIT_RESULT_SCHEMA,
        "status": status,
        "unavailable_reason": reason,
        "decisions": decisions,
        "usage": _sanitize_json_value(dict(usage or {})),
        "wall_s": round(float(wall_s), 3) if math.isfinite(float(wall_s)) else 0.0,
    }


def audit_assets_with_vlm(
    manifest: Mapping[str, Any],
    *,
    card_path_overrides: Mapping[str, str | Path] | None = None,
    scene_context_override: str | Path | None = _UNSET,
    policy: ReconPolicyConfig = DEFAULT_RECON_POLICY,
    vlm_config: Mapping[str, Any] | None = None,
    vlm_runner: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run one batched VLM visual geometry audit across all non-CAD Stage-C assets (strictly fail-closed)."""
    started = time.monotonic()
    raw_targets = list(manifest.get("targets") or ())
    if not raw_targets:
        return {
            "schema": ASSET_AUDIT_RESULT_SCHEMA,
            "status": "empty_targets",
            "unavailable_reason": None,
            "decisions": {},
            "usage": {},
            "wall_s": 0.0,
        }

    # Validate non-empty string entity_ids fail-closed and enforce CAD hard-lock defense-in-depth
    targets: list[Mapping[str, Any]] = []
    cad_locked_decisions: dict[str, dict[str, Any]] = {}
    seen_eids: set[str] = set()
    for idx, t in enumerate(raw_targets):
        if not isinstance(t, Mapping):
            return _accept_all_audit_result(
                manifest,
                status="fallback_error",
                reason=f"invalid_target_entry:index_{idx}",
                wall_s=time.monotonic() - started,
            )
        raw_eid = t.get("entity_id")
        if not isinstance(raw_eid, str) or not raw_eid.strip():
            return _accept_all_audit_result(
                manifest,
                status="fallback_error",
                reason=f"missing_or_blank_entity_id:index_{idx}",
                wall_s=time.monotonic() - started,
            )
        if raw_eid in seen_eids:
            return _accept_all_audit_result(
                manifest,
                status="fallback_error",
                reason=f"duplicate_entity_id:{raw_eid}",
                wall_s=time.monotonic() - started,
            )
        seen_eids.add(raw_eid)
        if str(t.get("mesh_source") or "") == "supplied_cad_mesh":
            cad_locked_decisions[raw_eid] = {
                "action": "accept",
                "reason": "cad_hard_lock_skipped",
                "bpy_script": None,
                "source": "cad_hard_lock",
            }
            continue
        targets.append(t)

    if not targets:
        return {
            "schema": ASSET_AUDIT_RESULT_SCHEMA,
            "status": "empty_targets",
            "unavailable_reason": None,
            "decisions": cad_locked_decisions,
            "usage": {},
            "wall_s": round(time.monotonic() - started, 3),
        }

    if not bool(policy.asset_audit_vlm_enabled):
        res_dis = _accept_all_audit_result(
            manifest,
            status="fallback_disabled",
            reason="asset_audit_vlm_disabled_by_policy",
            wall_s=time.monotonic() - started,
        )
        res_dis["decisions"].update(cad_locked_decisions)
        return res_dis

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
            unavail_reason = "asset_audit_model_not_configured"
        if not vlm_ready:
            res_un = _accept_all_audit_result(
                manifest,
                status="fallback_unavailable",
                reason=unavail_reason or "vlm_unavailable",
                wall_s=time.monotonic() - started,
            )
            res_un["decisions"].update(cad_locked_decisions)
            return res_un

    images: list[dict[str, str]] = []
    has_scene_ctx = False
    raw_ctx = manifest.get("scene_context_path") if scene_context_override is _UNSET else scene_context_override
    if isinstance(raw_ctx, (str, Path)) and str(raw_ctx).strip():
        ctx_p = Path(str(raw_ctx)).resolve()
        if ctx_p.is_file():
            images.append({"path": str(ctx_p)})
            has_scene_ctx = True

    for t in targets:
        eid = str(t["entity_id"])
        raw_p = card_path_overrides[eid] if (card_path_overrides and eid in card_path_overrides) else t.get("card_path")
        if not isinstance(raw_p, (str, Path)) or not str(raw_p).strip():
            res_miss = _accept_all_audit_result(
                manifest,
                status="fallback_error",
                reason=f"audit_card_missing:{eid}",
                wall_s=time.monotonic() - started,
            )
            res_miss["decisions"].update(cad_locked_decisions)
            return res_miss
        img_p = Path(str(raw_p)).resolve()
        if not img_p.is_file():
            res_miss = _accept_all_audit_result(
                manifest,
                status="fallback_error",
                reason=f"audit_card_missing:{eid}",
                wall_s=time.monotonic() - started,
            )
            res_miss["decisions"].update(cad_locked_decisions)
            return res_miss
        images.append({"path": str(img_p)})

    filtered_manifest = dict(manifest)
    filtered_manifest["targets"] = targets
    req: dict[str, Any] = {
        "provider": provider,
        "model": model_id or ("gpt-6.3-astra" if provider == "openai-codex" else "gpt-5.4"),
        "thinking": thinking,
        "system_prompt": ASSET_AUDITOR_SYSTEM_PROMPT,
        "user_text": build_asset_audit_user_prompt(filtered_manifest, has_scene_context_image=has_scene_ctx),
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
                timeout_s=float(vcfg.get("timeout_s") or 240.0),
                env_overrides=vcfg.get("env_overrides"),
            )
        )
    except Exception as exc:
        res_err = _accept_all_audit_result(
            manifest,
            status="fallback_error",
            reason=f"vlm_call_failed:{str(exc)[:240]}",
            wall_s=time.monotonic() - started,
        )
        res_err["decisions"].update(cad_locked_decisions)
        return res_err

    if not isinstance(raw_res, Mapping):
        res_err = _accept_all_audit_result(
            manifest,
            status="fallback_error",
            reason=f"invalid_vlm_response_type:{type(raw_res).__name__}",
            wall_s=time.monotonic() - started,
        )
        res_err["decisions"].update(cad_locked_decisions)
        return res_err

    usage = _sanitize_json_value(dict(raw_res.get("usage"))) if isinstance(raw_res.get("usage"), Mapping) else {}
    try:
        parsed = extract_json_object(str(raw_res.get("text") or ""))
    except Exception as exc:
        res_err = _accept_all_audit_result(
            manifest,
            status="fallback_error",
            reason=f"invalid_vlm_json:{str(exc)[:200]}",
            usage=usage,
            wall_s=time.monotonic() - started,
        )
        res_err["decisions"].update(cad_locked_decisions)
        return res_err

    raw_decs = parsed.get("decisions")
    if not isinstance(raw_decs, Mapping):
        res_err = _accept_all_audit_result(
            manifest,
            status="fallback_error",
            reason="missing_decisions_mapping",
            usage=usage,
            wall_s=time.monotonic() - started,
        )
        res_err["decisions"].update(cad_locked_decisions)
        return res_err

    decisions: dict[str, dict[str, Any]] = dict(cad_locked_decisions)
    rebuild_requested = 0
    refine_requested = 0
    escalate_requested = 0
    vlm_accepted = 0
    ast_rejected_for_repair: list[dict[str, Any]] = []
    for t in targets:
        eid = str(t["entity_id"])
        src_t = str(t.get("mesh_source") or "")
        item = raw_decs.get(eid)
        if not isinstance(item, Mapping):
            decisions[eid] = {
                "action": "accept",
                "reason": "vlm_omitted_target_default_accept",
                "bpy_script": None,
                "source": "fallback_accept",
            }
            continue
        act = str(item.get("action") or "").strip().lower()
        reason_txt = str(item.get("reason") or "").strip()[:400]
        if act == "accept":
            decisions[eid] = {
                "action": "accept",
                "reason": reason_txt,
                "bpy_script": None,
                "source": "vlm",
            }
            vlm_accepted += 1
        elif act == "escalate_to_neural_3d":
            if src_t != "parametric_blender_created":
                decisions[eid] = {
                    "action": "accept",
                    "reason": f"escalate_only_allowed_for_parametric_blender(src={src_t!r})",
                    "bpy_script": None,
                    "source": "fallback_accept",
                    "vlm_rejected_reason": "escalate_only_allowed_for_parametric_blender",
                }
                continue
            decisions[eid] = {
                "action": "escalate_to_neural_3d",
                "reason": reason_txt,
                "bpy_script": None,
                "source": "vlm",
            }
            vlm_accepted += 1
            escalate_requested += 1
        elif act in ("refine_in_blender", "rebuild_with_blender"):
            script = item.get("bpy_script")
            if not isinstance(script, str) or not script.strip():
                decisions[eid] = {
                    "action": "accept",
                    "reason": f"vlm_{act}_missing_bpy_script_fallback_accept",
                    "bpy_script": None,
                    "source": "fallback_accept",
                    "vlm_rejected_reason": "missing_bpy_script",
                }
                continue
            try:
                audit_blender_script_ast(script, mode="edit")
            except (BlenderScriptSecurityError, BlenderMeshEditError) as exc:
                err_s = str(exc)[:200]
                decisions[eid] = {
                    "action": "accept",
                    "reason": f"vlm_{act}_ast_rejected_fallback_accept:{err_s}",
                    "bpy_script": None,
                    "source": "fallback_accept",
                    "vlm_rejected_reason": f"ast_rejected:{err_s}",
                }
                ast_rejected_for_repair.append(
                    {
                        "entity_id": eid,
                        "action": act,
                        "error": err_s,
                        "reason": reason_txt,
                        "previous_script": script,
                    }
                )
                continue
            decisions[eid] = {
                "action": act,
                "reason": reason_txt,
                "bpy_script": script,
                "source": "vlm",
            }
            vlm_accepted += 1
            if act == "refine_in_blender":
                refine_requested += 1
            else:
                rebuild_requested += 1
        else:
            decisions[eid] = {
                "action": "accept",
                "reason": f"vlm_invalid_action_fallback_accept:{act!r}",
                "bpy_script": None,
                "source": "fallback_accept",
                "vlm_rejected_reason": f"invalid_action:{act!r}",
            }

    # Bounded 1-shot AST syntax self-repair for targets whose Blender script failed sandbox syntax checks
    # (e.g., accidental GeneratorExp). Security AST rules remain 100% unchanged and strictly fail-closed.
    if ast_rejected_for_repair:
        repair_lines = [
            "One or more of your Blender scripts (`refine_in_blender` / `rebuild_with_blender`) were rejected by the STRICT AST SANDBOX.",
            "Rewrite ONLY the listed `entity_id`(s) using explicit for-loops or list comprehensions (`[...]`) — NO generator expressions, yield, async, dunders, or forbidden APIs.",
            "",
        ]
        for entry in ast_rejected_for_repair:
            repair_lines.append(
                f"- entity_id={entry['entity_id']!r} | action={entry['action']!r} | sandbox_error={entry['error']!r}"
            )
            repair_lines.append(f"  previous_reason={entry['reason']!r}")
            repair_lines.append("  previous_script:")
            repair_lines.append(entry["previous_script"])
            repair_lines.append("")
        repair_lines.append(
            "Return ONLY one JSON object `{\"decisions\": {\"<entity_id>\": {\"action\": \"refine_in_blender\"|\"rebuild_with_blender\"|\"accept\", \"reason\": \"...\", \"bpy_script\": ...}}}` for the listed entity_id(s)."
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
                    timeout_s=float(vcfg.get("timeout_s") or 240.0),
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
            rep_decs = rep_parsed.get("decisions") if isinstance(rep_parsed, Mapping) else None
            if isinstance(rep_decs, Mapping):
                for entry in ast_rejected_for_repair:
                    eid = entry["entity_id"]
                    item = rep_decs.get(eid)
                    if not isinstance(item, Mapping):
                        continue
                    act = str(item.get("action") or "").strip().lower()
                    reason_txt = str(item.get("reason") or entry["reason"]).strip()[:400]
                    if act in ("refine_in_blender", "rebuild_with_blender"):
                        script = item.get("bpy_script")
                        if isinstance(script, str) and script.strip():
                            try:
                                audit_blender_script_ast(script, mode="edit")
                            except (BlenderScriptSecurityError, BlenderMeshEditError):
                                continue
                            decisions[eid] = {
                                "action": act,
                                "reason": reason_txt,
                                "bpy_script": script,
                                "source": "vlm_ast_repaired",
                            }
                            vlm_accepted += 1
                            if act == "refine_in_blender":
                                refine_requested += 1
                            else:
                                rebuild_requested += 1
                    elif act == "accept":
                        decisions[eid] = {
                            "action": "accept",
                            "reason": reason_txt,
                            "bpy_script": None,
                            "source": "vlm_ast_repaired",
                        }
                        vlm_accepted += 1
        except Exception:
            pass

    return {
        "schema": ASSET_AUDIT_RESULT_SCHEMA,
        "status": "vlm_audited" if vlm_accepted > 0 else "fallback_invalid_vlm_output",
        "provider": _sanitize_json_value(provider),
        "model": _sanitize_json_value(req["model"]),
        "unavailable_reason": None,
        "vlm_accepted_count": vlm_accepted,
        "refine_requested_count": refine_requested,
        "rebuild_requested_count": rebuild_requested,
        "escalate_requested_count": escalate_requested,
        "decisions": decisions,
        "usage": usage,
        "wall_s": round(time.monotonic() - started, 3),
    }


def apply_asset_audit_rebuilds(
    *,
    assets_dir: str | Path,
    assets: Sequence[BuiltObjectAsset],
    audit_doc: Mapping[str, Any],
    manifest: Mapping[str, Any] | None = None,
    deployment: Mapping[str, Any] | None = None,
    policy: ReconPolicyConfig = DEFAULT_RECON_POLICY,
    blender_bin: str | Path | None = None,
    track: str = "monocular_rgb",
    scene_geom: SceneGeometryArtifact | None = None,
    discovery: ObjectDiscoveryArtifact | None = None,
    neural_batch_runner: Callable[..., str] | None = None,
) -> tuple[list[BuiltObjectAsset], dict[str, Any]]:
    """Authoritative SSOT applier for Stage-C VLM asset audit actions (refine, rebuild, escalate; zero premature CoACD)."""
    adir = Path(assets_dir).resolve()
    audit_dir = adir / "asset_audit"
    audit_dir.mkdir(parents=True, exist_ok=True)

    if "decisions" in audit_doc:
        raw_decs = audit_doc["decisions"]
        if not isinstance(raw_decs, Mapping):
            raise ValueError(f"audit_doc['decisions'] must be a mapping, got {type(raw_decs).__name__}")
    else:
        raw_decs = audit_doc
    if not isinstance(raw_decs, Mapping):
        raise ValueError("audit_doc must be a mapping or contain a 'decisions' mapping")

    # Preserve an immutable pre-audit snapshot once so repeat --resume-from-stage-d runs are 100% idempotent & reversible.
    pre_audit_path = adir / "BUILT_ASSETS_PRE_AUDIT.json"
    pre_audit_payload: str | None = None
    if not pre_audit_path.is_file():
        pre_audit_payload = (
            json.dumps([a.to_dict() for a in assets], indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        )

    if manifest is None:
        man_p = audit_dir / "ASSET_AUDIT_MANIFEST.json"
        if man_p.is_file():
            manifest = json.loads(man_p.read_text(encoding="utf-8"))
    pca_by_eid: dict[str, list[float]] = {}
    cutout_by_eid: dict[str, Path] = {}
    trusted_cutout_roots: list[Path] = [adir, (adir.parent / "stage_b_discovery").resolve()]
    disc_by_eid = {o.entity_id: o for o in discovery.objects} if discovery is not None else {}
    for dobj in disc_by_eid.values():
        if dobj.cutout_rgba_path:
            dp_parent = Path(dobj.cutout_rgba_path).resolve().parent
            if dp_parent not in trusted_cutout_roots:
                trusted_cutout_roots.append(dp_parent)

    if isinstance(manifest, Mapping):
        for t in manifest.get("targets") or ():
            if not isinstance(t, Mapping):
                continue
            eid_t = str(t.get("entity_id") or "")
            parsed_pca = _parse_optional_pca_extents(t.get("observed_cloud_pca_extents_m"))
            if eid_t and parsed_pca is not None:
                pca_by_eid[eid_t] = parsed_pca
            if eid_t:
                safe_cp = _resolve_trusted_cutout_path(
                    t.get("cutout_path"), trusted_roots=trusted_cutout_roots
                )
                if safe_cp is not None:
                    cutout_by_eid[eid_t] = safe_cp

    for eid_d, dobj in disc_by_eid.items():
        safe_dcp = _resolve_trusted_cutout_path(
            dobj.cutout_rgba_path, trusted_roots=trusted_cutout_roots
        )
        if safe_dcp is not None:
            cutout_by_eid[eid_d] = safe_dcp

    updated: list[BuiltObjectAsset] = [BuiltObjectAsset.from_dict(a.to_dict()) for a in assets]
    asset_by_eid = {a.entity_id: a for a in updated}
    applied_summary: dict[str, dict[str, Any]] = {}
    refined_eids: list[str] = []
    rebuilt_eids: list[str] = []
    escalated_eids: list[str] = []
    used_tokens: set[str] = set()
    used_out_objs: set[Path] = set()
    pending_escalations: list[dict[str, Any]] = []

    for asset in updated:
        eid = asset.entity_id
        dec = raw_decs.get(eid)
        if not isinstance(dec, Mapping):
            applied_summary[eid] = {"action": "accept", "applied": False, "source": "untouched"}
            continue
        act = str(dec.get("action") or "accept").strip().lower()
        if act == "accept" or act not in VALID_AUDIT_ACTIONS:
            applied_summary[eid] = {
                "action": "accept",
                "applied": False,
                "reason": str(dec.get("reason") or "")[:300],
            }
            continue
        if asset.mesh_source == "supplied_cad_mesh" or str(track) == "mocap":
            applied_summary[eid] = {
                "action": act,
                "applied": False,
                "rejected_reason": "cad_or_mocap_hard_lock",
            }
            continue

        if act == "escalate_to_neural_3d":
            if asset.mesh_source != "parametric_blender_created":
                applied_summary[eid] = {
                    "action": act,
                    "applied": False,
                    "rejected_reason": f"escalate_only_allowed_for_parametric_blender(src={asset.mesh_source!r})",
                }
                continue
            cut_p = cutout_by_eid.get(eid)
            if cut_p is None or not cut_p.is_file():
                applied_summary[eid] = {
                    "action": act,
                    "applied": False,
                    "rejected_reason": "missing_cutout_rgba_for_neural_escalation",
                }
                continue
            safe_tok = _unique_audit_asset_token(eid, used_tokens)
            obj_dir = _assert_within_dir(adir / safe_tok, adir, label=f"asset_dir({eid})")
            obj_dir.mkdir(parents=True, exist_ok=True)
            out_obj = _assert_within_dir(
                obj_dir / f"{safe_tok}_audit_escalated.obj",
                adir,
                label=f"escalated_obj({eid})",
            )
            raw_obj = _assert_within_dir(
                obj_dir / f"{safe_tok}_audit_escalated_raw.obj",
                adir,
                label=f"escalated_raw_obj({eid})",
            )
            if out_obj in used_out_objs:
                raise ValueError(f"Output OBJ collision for entity_id={eid!r}: {out_obj}")
            used_out_objs.add(out_obj)
            pending_escalations.append(
                {
                    "entity_id": eid,
                    "cutout_path": cut_p,
                    "out_obj": out_obj,
                    "raw_obj": raw_obj,
                    "obs_pca_extents_m": pca_by_eid.get(eid),
                    "reason": str(dec.get("reason") or "")[:300],
                }
            )
            continue

        # refine_in_blender | rebuild_with_blender
        script = dec.get("bpy_script")
        if not isinstance(script, str) or not script.strip():
            applied_summary[eid] = {
                "action": act,
                "applied": False,
                "rejected_reason": "missing_bpy_script",
            }
            continue

        safe_tok = _unique_audit_asset_token(eid, used_tokens)
        obj_dir = _assert_within_dir(adir / safe_tok, adir, label=f"asset_dir({eid})")
        obj_dir.mkdir(parents=True, exist_ok=True)
        suffix_lbl = "audit_refined" if act == "refine_in_blender" else "audit_rebuilt"
        out_obj = _assert_within_dir(
            obj_dir / f"{safe_tok}_{suffix_lbl}.obj",
            adir,
            label=f"{suffix_lbl}_obj({eid})",
        )
        if out_obj in used_out_objs:
            raise ValueError(f"Output OBJ collision for entity_id={eid!r}: {out_obj}")
        used_out_objs.add(out_obj)
        ref_extents = pca_by_eid.get(eid)
        try:
            edit_res = run_blender_mesh_edit(
                in_obj=Path(asset.mesh_path).resolve(),
                out_obj=out_obj,
                bpy_script=script,
                deployment=deployment,
                policy=policy,
                blender_bin=blender_bin,
                mesh_source=asset.mesh_source,
                track=str(track),
                entity_id=safe_tok,
                reference_extents_m=ref_extents,
                skip_coacd=True,
            )
        except Exception as exc:
            applied_summary[eid] = {
                "action": act,
                "applied": False,
                "rejected_reason": f"blender_{act}_failed:{str(exc)[:300]}",
            }
            continue

        hyg = edit_res["hygiene"]
        asset.mesh_path = str(out_obj)
        asset.mesh_source = (
            "blender_refined_from_rgb_audit"
            if act == "refine_in_blender"
            else "blender_rebuilt_from_rgb_audit"
        )
        asset.coacd_hull_paths = []
        asset.scale_factor_applied = 1.0
        asset.metric_scale_basis = (
            f"vlm_asset_audit_{act}(obs_pca={ref_extents})" if ref_extents else f"vlm_asset_audit_{act}"
        )
        asset.watertight = bool(hyg.get("is_strict_watertight_manifold"))
        asset.bbox_extents_m = [round(float(x), 5) for x in hyg["extents_m"]]
        # Whole-mesh refine or rebuild may re-center/re-orient geometry, superseding any pre-audit articulated part meshes / URDF / joint spec
        asset.part_mesh_paths = {}
        asset.urdf_path = None
        asset.joint_spec = None
        if act == "rebuild_with_blender":
            rebuilt_eids.append(eid)
        else:
            refined_eids.append(eid)
        applied_summary[eid] = {
            "action": act,
            "applied": True,
            "out_obj": str(out_obj),
            "coacd_deferred_to_stage_e": True,
            "bbox_extents_m": asset.bbox_extents_m,
            "reference_extents_m": ref_extents,
            "watertight": asset.watertight,
            "reason": str(dec.get("reason") or "")[:300],
        }

    # Single-batch reverse escalation to neural 3D for any parametric_blender assets that need freeform contours.
    if pending_escalations:
        from pass1.recon.hybrid_asset_builder import escalate_assets_to_neural_3d

        # Enrich with exact observed 3D depth point clouds when scene_geom & discovery are available.
        if (
            scene_geom is not None
            and Path(scene_geom.depth_maps_npz).is_file()
            and Path(scene_geom.T_world_camera_npz).is_file()
        ):
            K_esc = np.asarray(scene_geom.K, dtype=np.float64)
            with np.load(scene_geom.depth_maps_npz, allow_pickle=False) as dz:
                dm_esc = np.asarray(dz["depth_m"], dtype=np.float64)
            with np.load(scene_geom.T_world_camera_npz, allow_pickle=False) as cz:
                twc_esc = np.asarray(cz["T_world_camera"], dtype=np.float64)
            for pe in pending_escalations:
                dobj = disc_by_eid.get(pe["entity_id"])
                if dobj is not None and Path(dobj.mask_npz_path).is_file():
                    with np.load(dobj.mask_npz_path, allow_pickle=False) as mz:
                        msks = np.asarray(mz["masks"], dtype=bool)
                    fb = int(dobj.best_frame_idx)
                    if 0 <= fb < len(msks) and fb < len(dm_esc) and fb < len(twc_esc):
                        pts_w, _ = compute_observed_cloud_and_pca(
                            depth_map=dm_esc[fb],
                            K=K_esc,
                            T_wc_frame=twc_esc[fb],
                            mask=msks[fb],
                            policy=policy,
                        )
                        pe["obs_pts_world"] = pts_w
        try:
            esc_results = escalate_assets_to_neural_3d(
                escalate_entries=pending_escalations,
                assets_dir=adir,
                deployment=deployment or {},
                policy=policy,
                neural_batch_runner=neural_batch_runner,
            )
            for pe in pending_escalations:
                eid = pe["entity_id"]
                er = esc_results.get(eid)
                if not er:
                    applied_summary[eid] = {
                        "action": "escalate_to_neural_3d",
                        "applied": False,
                        "rejected_reason": "neural_escalation_missing_output",
                    }
                    continue
                if er.get("error"):
                    applied_summary[eid] = {
                        "action": "escalate_to_neural_3d",
                        "applied": False,
                        "rejected_reason": str(er["error"])[:300],
                    }
                    continue
                asset = asset_by_eid[eid]
                asset.mesh_path = str(er["mesh_path"])
                asset.mesh_source = str(er["mesh_source"])
                asset.coacd_hull_paths = []
                asset.scale_factor_applied = float(er["scale_factor_applied"])
                asset.metric_scale_basis = str(er["metric_scale_basis"])
                asset.watertight = bool(er["watertight"])
                asset.bbox_extents_m = list(er["bbox_extents_m"])
                asset.part_mesh_paths = {}
                asset.urdf_path = None
                asset.joint_spec = None
                escalated_eids.append(eid)
                applied_summary[eid] = {
                    "action": "escalate_to_neural_3d",
                    "applied": True,
                    "out_obj": asset.mesh_path,
                    "mesh_source": asset.mesh_source,
                    "coacd_deferred_to_stage_e": True,
                    "bbox_extents_m": asset.bbox_extents_m,
                    "watertight": asset.watertight,
                    "reason": pe["reason"],
                }
        except Exception as exc:
            err_msg = f"neural_escalation_failed:{str(exc)[:300]}"
            for pe in pending_escalations:
                applied_summary[pe["entity_id"]] = {
                    "action": "escalate_to_neural_3d",
                    "applied": False,
                    "rejected_reason": err_msg,
                }

    receipt = _sanitize_json_value(
        {
            "schema": ASSET_AUDIT_RESULT_SCHEMA,
            "status": str(audit_doc.get("status") or "audit_applied"),
            "provider": audit_doc.get("provider"),
            "model": audit_doc.get("model"),
            "refined_entity_ids": refined_eids,
            "rebuilt_entity_ids": rebuilt_eids,
            "escalated_entity_ids": escalated_eids,
            "usage": dict(audit_doc.get("usage") or {}) if isinstance(audit_doc.get("usage"), Mapping) else {},
            "applied": applied_summary,
        }
    )

    # Pre-serialize BOTH files strictly (allow_nan=False) in memory BEFORE writing either to disk (zero torn state!)
    built_assets_payload = (
        json.dumps([a.to_dict() for a in updated], indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    receipt_payload = json.dumps(receipt, indent=2, ensure_ascii=False, allow_nan=False) + "\n"

    if pre_audit_payload is not None and not pre_audit_path.is_file():
        tmp_pre = adir / ".BUILT_ASSETS_PRE_AUDIT.json.tmp"
        tmp_pre.write_text(pre_audit_payload, encoding="utf-8")
        tmp_pre.replace(pre_audit_path)

    tmp_ba = adir / ".BUILT_ASSETS.json.tmp"
    tmp_ba.write_text(built_assets_payload, encoding="utf-8")
    tmp_ba.replace(adir / "BUILT_ASSETS.json")

    tmp_rec = audit_dir / ".ASSET_AUDIT_APPLIED.json.tmp"
    tmp_rec.write_text(receipt_payload, encoding="utf-8")
    tmp_rec.replace(audit_dir / "ASSET_AUDIT_APPLIED.json")
    return updated, receipt


def validate_remote_audit_card_path(remote_card_path: str, remote_assets_dir: str) -> str:
    """Reject path traversal, control chars, trailing '/', non-images, or cards outside ``<remote_assets_dir>/asset_audit``."""
    base = str(PurePosixPath(str(remote_assets_dir).rstrip("/")) / "asset_audit")
    return _validate_remote_contained_posix_file(
        remote_card_path,
        base,
        allowed_suffixes=_VALID_CARD_EXTS,
        label="remote asset audit card",
        file_kind="an image file",
    )


__all__ = [
    "ASSET_AUDITOR_SYSTEM_PROMPT",
    "ASSET_AUDIT_MANIFEST_SCHEMA",
    "ASSET_AUDIT_RESULT_SCHEMA",
    "VALID_AUDIT_ACTIONS",
    "apply_asset_audit_rebuilds",
    "audit_assets_with_vlm",
    "build_asset_audit_cards",
    "build_asset_audit_user_prompt",
    "compute_observed_cloud_pca_extents",
    "validate_remote_audit_card_path",
    "validate_remote_manifest_path",
]
