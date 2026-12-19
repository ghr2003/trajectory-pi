"""Shared Torch SO(3) logarithm for reference geometry."""

import torch


def rotation_log(R):
    """Shortest SO(3) logarithm, including rotations near pi."""
    r00,r11,r22=R[...,0,0],R[...,1,1],R[...,2,2]
    absolute=torch.stack([1+r00+r11+r22,1+r00-r11-r22,1-r00+r11-r22,1-r00-r11+r22],-1).clamp_min(1e-16).sqrt()
    candidates=torch.stack([
        torch.stack([absolute[...,0].square(),R[...,2,1]-R[...,1,2],R[...,0,2]-R[...,2,0],R[...,1,0]-R[...,0,1]],-1),
        torch.stack([R[...,2,1]-R[...,1,2],absolute[...,1].square(),R[...,1,0]+R[...,0,1],R[...,0,2]+R[...,2,0]],-1),
        torch.stack([R[...,0,2]-R[...,2,0],R[...,1,0]+R[...,0,1],absolute[...,2].square(),R[...,2,1]+R[...,1,2]],-1),
        torch.stack([R[...,1,0]-R[...,0,1],R[...,2,0]+R[...,0,2],R[...,2,1]+R[...,1,2],absolute[...,3].square()],-1)],-2)/(2*absolute[...,None].clamp_min(.1))
    choice=absolute.argmax(-1)
    quaternion=candidates.gather(-2,choice[...,None,None].expand(*choice.shape,1,4)).squeeze(-2)
    quaternion=quaternion/torch.linalg.vector_norm(quaternion,dim=-1,keepdim=True).clamp_min(1e-12)
    quaternion=torch.where(quaternion[...,:1]<0,-quaternion,quaternion)
    imaginary=quaternion[...,1:];length=imaginary.norm(dim=-1)
    angle=2*torch.atan2(length,quaternion[...,0])
    scale=torch.where(length>1e-12,angle/length.clamp_min(1e-12),2.)
    return imaginary*scale[...,None]
