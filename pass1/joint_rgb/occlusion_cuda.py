"""Fused FP64 ray/triangle tests for a batch of original camera frames."""
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['ray_rows', 'tri_rows'])
def _hide(origin, direction, extent, valid, triangles, tolerance, output,
          ray_rows, tri_rows, samples: tl.constexpr, rays: tl.constexpr, faces: tl.constexpr):
    rid = tl.program_id(0) * rays + tl.arange(0, rays)
    fid = tl.program_id(1) * faces + tl.arange(0, faces)
    live = tl.load(valid + rid, rid < ray_rows, other=False) & (rid < ray_rows)
    if tl.sum(live.to(tl.int32), axis=0) > 0:
        frame = rid // samples
        dx = tl.load(direction + 3 * rid, live, other=0)[:, None]
        dy = tl.load(direction + 3 * rid + 1, live, other=0)[:, None]
        dz = tl.load(direction + 3 * rid + 2, live, other=0)[:, None]
        ox = tl.load(origin + 3 * frame, live, other=0)[:, None]
        oy = tl.load(origin + 3 * frame + 1, live, other=0)[:, None]
        oz = tl.load(origin + 3 * frame + 2, live, other=0)[:, None]
        end = tl.load(extent + rid, live, other=0)[:, None] - tl.load(tolerance)
        inside = fid < tri_rows
        a = 9 * fid
        ax = tl.load(triangles + a, inside, other=0)[None, :]
        ay = tl.load(triangles + a + 1, inside, other=0)[None, :]
        az = tl.load(triangles + a + 2, inside, other=0)[None, :]
        e1x = tl.load(triangles + a + 3, inside, other=0)[None, :]
        e1y = tl.load(triangles + a + 4, inside, other=0)[None, :]
        e1z = tl.load(triangles + a + 5, inside, other=0)[None, :]
        e2x = tl.load(triangles + a + 6, inside, other=0)[None, :]
        e2y = tl.load(triangles + a + 7, inside, other=0)[None, :]
        e2z = tl.load(triangles + a + 8, inside, other=0)[None, :]
        cx = dy * e2z - dz * e2y
        cy = dz * e2x - dx * e2z
        cz = dx * e2y - dy * e2x
        det = (e1x * cx + e1y * cy) + e1z * cz
        nonparallel = tl.abs(det) > 1e-12
        inv = 1.0 / tl.where(nonparallel, det, 1.0)
        sx, sy, sz = ox - ax, oy - ay, oz - az
        u = ((sx * cx + sy * cy) + sz * cz) * inv
        qx = sy * e1z - sz * e1y
        qy = sz * e1x - sx * e1z
        qz = sx * e1y - sy * e1x
        v = ((dx * qx + dy * qy) + dz * qz) * inv
        distance = ((e2x * qx + e2y * qy) + e2z * qz) * inv
        hit = (live[:, None] & inside[None, :] & nonparallel & (u >= 0) & (v >= 0) &
               (u + v <= 1) & (distance > 0) & (distance < end))
        hidden = tl.sum(hit.to(tl.int32), axis=1) > 0
        tl.atomic_or(output + rid, 1, sem='relaxed', mask=hidden & live)


def hidden(origins, samples, valid, triangles, tolerance, triangle_chunk):
    """Return [frame,sample] occlusion with no dense ray×triangle allocation."""
    delta = samples - origins[:, None]
    length = torch.linalg.vector_norm(delta, dim=-1)
    directions = (delta / length.clamp_min(1e-12)[..., None]).contiguous()
    output = torch.zeros_like(valid, dtype=torch.int32)
    rays = 8
    faces = triton.next_power_of_2(min(triangle_chunk, 128))
    _hide[(triton.cdiv(valid.numel(),rays), triton.cdiv(len(triangles),faces))](
        origins.contiguous(),directions,length,valid.contiguous(),triangles,tolerance,output,
        valid.numel(),len(triangles),valid.shape[1],rays,faces,enable_fp_fusion=False,
    )
    return output.bool()
