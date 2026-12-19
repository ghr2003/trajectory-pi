"""Batched differentiable residuals over frozen visual witness sets."""
import torch


def sample_owned_colors(rgb, owned, frames, observations, uv, source_extent):
    """Bilinear RGB lookup using only contributing pixels with target ownership."""
    height,width=rgb.shape[1:3]
    extent=torch.as_tensor(source_extent,device=uv.device,dtype=uv.dtype)
    scaled=uv/extent*uv.new_tensor([width-1,height-1])
    base=scaled.floor()
    fraction=scaled-base
    corners=base.to(torch.long)[...,None,:]+torch.tensor([[0,0],[1,0],[0,1],[1,1]],device=uv.device)
    x,y=corners.unbind(-1)
    in_image=(x>=0)&(x<width)&(y>=0)&(y<height)
    x=x.clamp(0,width-1);y=y.clamp(0,height-1)
    wx,wy=fraction.unbind(-1)
    weights=torch.stack([(1-wx)*(1-wy),wx*(1-wy),(1-wx)*wy,wx*wy],-1)
    weights=weights*(owned[observations[:,None,None],y,x]&in_image)
    colors=rgb[frames[:,None,None],y,x].to(uv.dtype)/255
    coverage=weights.sum(-1)
    mean=(colors*weights[...,None]).sum(-2)/coverage.clamp_min(torch.finfo(uv.dtype).eps)[...,None]
    return mean,coverage



def align_seed_centers(translations, camera, rays_camera, alpha, *, plane=None, support=None, bottom=None):
    """Project each center onto its observed pixel ray and, when supported, its rest plane."""
    origins = camera[..., :3, 3] * alpha
    camera_rotation = camera[..., :3, :3]
    rays = (camera_rotation @ rays_camera[..., None]).squeeze(-1)
    depth = ((translations - origins) * camera_rotation[..., :, 2]).sum(-1)
    aligned = origins + depth.clamp_min(1e-5)[..., None] * rays
    if plane is None:
        return aligned, torch.zeros_like(depth, dtype=torch.bool)
    normal, offset = plane[:3], plane[3] * alpha
    slope = rays @ normal
    nonparallel = slope.abs() > torch.finfo(slope.dtype).eps ** .5
    safe_slope = torch.where(nonparallel, slope, 1.)
    rest_depth = -(origins @ normal + offset + bottom) / safe_slope
    intersection = nonparallel & (rest_depth > 1e-5) & torch.isfinite(rest_depth)
    on_ray = origins + rest_depth[..., None] * rays
    normal_distance = aligned @ normal + offset + bottom
    on_plane = aligned - normal_distance[..., None] * normal
    supported = torch.where(intersection[..., None], on_ray, on_plane)
    return torch.where(support[..., None], supported, aligned), support & intersection


def contact_distance(hand_world, surface_world, source_hand_uv, surface_uv, visible, *, sigma_px, temperature_m):
    """Geometry distance marginalized over corresponding camera-facing surface samples."""
    # The zero case carries no information. A finite dummy prevents gradients
    # through an undefined log-normalizer in a fully hidden observation.
    no_surface=~visible.any(-1)
    allowed=visible|no_surface[:,None]
    image=torch.cdist(source_hand_uv,surface_uv,compute_mode='donot_use_mm_for_euclid_dist')
    image_prior=(-.5*(image/sigma_px).square()).masked_fill(~allowed[:,None],-torch.inf)
    distance=torch.cdist(hand_world,surface_world,compute_mode='donot_use_mm_for_euclid_dist')
    result=temperature_m*(torch.logsumexp(image_prior,dim=-1)-
                           torch.logsumexp(image_prior-distance/temperature_m,dim=-1))
    return torch.where(no_surface[:,None],0.,result.clamp_min(0))
