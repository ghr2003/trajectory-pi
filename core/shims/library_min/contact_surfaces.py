"""Minimal contact_surfaces shim for core/sim/contact_tracking.py."""
from functools import lru_cache
import hashlib
import json
import mujoco
import numpy as np

HAND_SURFACE_KINDS = {"exposed_silicone", "finger_collision", "palm_collision"}


def _rot(q):
    out = np.empty(9)
    mujoco.mju_quat2Mat(out, q)
    return out.reshape(3, 3)


def collision_surface(model, sid, side, digit, body, geom_ids, *, kind):
    points, normals, proxies = [], [], []
    for geom in geom_ids:
        gt = mujoco.mjtGeom(int(model.geom_type[geom]))
        if gt == mujoco.mjtGeom.mjGEOM_MESH:
            mid = int(model.geom_dataid[geom])
            va, vn, fa, fn = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid]), int(model.mesh_faceadr[mid]), int(model.mesh_facenum[mid])
            tris = (model.mesh_vert[va:va + vn].astype(float) @ _rot(model.geom_quat[geom]).T + model.geom_pos[geom])[model.mesh_face[fa:fa + fn]]
            n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
            norm = np.linalg.norm(n, axis=1)
            u = norm > 0
            if not u.any():
                continue
            points.extend(tris[u].mean(1))
            normals.extend(n[u] / norm[u, None])
        else:
            a, b, c = model.geom_size[geom]
            axes, orient = np.vstack((np.eye(3), -np.eye(3))), _rot(model.geom_quat[geom])
            if gt in (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER):
                ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)
                dirs = np.column_stack((np.cos(ang), np.sin(ang), np.zeros_like(ang)))
                lp = a * dirs[None] + np.linspace(-b, b, 5)[:, None, None] * np.array([0.0, 0.0, 1.0])
                ext, caps = (a + b if gt == mujoco.mjtGeom.mjGEOM_CAPSULE else b), axes[[2, 5]]
                points.extend(np.vstack((lp.reshape(-1, 3), ext * caps)) @ orient.T + model.geom_pos[geom])
                normals.extend(np.vstack((np.tile(dirs, (5, 1)), caps)) @ orient.T)
            else:
                points.extend((axes * ([a, a, a] if gt == mujoco.mjtGeom.mjGEOM_SPHERE else [a, b, c])) @ orient.T + model.geom_pos[geom])
                normals.extend(axes @ orient.T)
        proxies.append(geom)
    if not points:
        return None
    pts, nrms = np.asarray(points), np.asarray(normals)
    sel = np.linspace(0, len(pts) - 1, min(128, len(pts)), dtype=int)
    return dict(id=sid, kind=kind, hand=side, digit=digit, body_id=body,
                mesh_identity=hashlib.sha256(pts.tobytes() + nrms.tobytes()).hexdigest(),
                witness_count=len(sel), _points=pts[sel], _normals=nrms[sel], _proxy=proxies,
                collision_geom_names=[model.geom(g).name for g in proxies])


def registry(model, embodiment=None):
    return _registry(model, None if embodiment is None else json.dumps(embodiment, sort_keys=True))


@lru_cache(maxsize=8)
def _registry(model, embodiment_key):
    from scene_adapter.embodiment import RobotEmbodimentSpec, collision_geom_ids
    emb = RobotEmbodimentSpec.sharpa_wave() if embodiment_key is None else RobotEmbodimentSpec.from_dict(json.loads(embodiment_key))
    bound = emb.resolve_surfaces(model) if embodiment_key is not None else {}
    entries = {}
    for side, hand in emb.hands.items():
        ps = bound.get((side, "palm"))
        pb = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_hand_C_MC") if ps is None else ps["body_id"]
        if pb >= 0:
            pg = collision_geom_ids(model, pb, [], side) if ps is None else ps["primary_geom_ids"]
            palm = collision_surface(model, f"pad:{side}:palm", side, "palm", pb, pg, kind="palm_collision")
            if palm is not None:
                entries[palm["id"]] = palm
        for digit, spec in hand["contact_surfaces"].items():
            if digit == "palm":
                continue
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, spec["body"])
            if bid >= 0:
                res = bound.get((side, digit))
                primary = res["primary_geom_ids"] if res is not None else collision_geom_ids(model, bid, [], side)
                s = collision_surface(model, f"surface:{side}:{digit}:dp", side, digit, bid, primary, kind="finger_collision")
                if s is not None:
                    entries[s["id"]] = s
    return entries
