"""Exact sampled point/triangle distance; CUDA batch execution is required."""
import numpy as np

_cache={}
_torch=None
_checked_cuda=False
last_backend='not_run'


def closest(points,triangles):
    global _torch,_checked_cuda,last_backend
    if not _checked_cuda:
        try:
            import torch
            if torch.cuda.is_available():_torch=torch
        except ImportError:pass
        _checked_cuda=True
    if _torch is None:
        raise RuntimeError('Visible surface distance requires CUDA. Select the configured GPU Python; no CPU fallback was run.')
    xp=_torch;key=id(triangles)
    cached=_cache.get(key)
    if cached is None or cached[0] is not triangles:
        tri=xp.as_tensor(triangles,dtype=xp.float64,device='cuda')
        a,b,c=tri[:,0],tri[:,1],tri[:,2];ab=b-a;ac=c-a
        normal=xp.linalg.cross(ab,ac)
        n2=(normal*normal).sum(-1);d00=(ab*ab).sum(-1);d01=(ab*ac).sum(-1);d11=(ac*ac).sum(-1)
        if not bool((n2>1e-24).any()):raise ValueError('No nondegenerate target triangles')
        cached=(triangles,a,b,c,ab,ac,normal,n2,d00,d01,d11)
        if len(_cache)>=16:_cache.pop(next(iter(_cache)))
        _cache[key]=cached
    _,a,b,c,ab,ac,normal,n2,d00,d01,d11=cached
    floor=lambda x:xp.clip(x,1e-24,None)
    targets=[];indices=[];distances=[]
    batch=max(1,min(len(points),2000000//len(triangles)))
    for start in range(0,len(points),batch):
        p=xp.as_tensor(points[start:start+batch],dtype=xp.float64,device='cuda')
        p=p[:,None,:];delta=p-a
        project=p-((delta*normal).sum(-1)/floor(n2))[...,None]*normal
        v=project-a;d20=(v*ab).sum(-1);d21=(v*ac).sum(-1);den=floor(d00*d11-d01*d01)
        u=(d11*d20-d01*d21)/den;w=(d00*d21-d01*d20)/den
        inside=(u>=0)&(w>=0)&(u+w<=1)&(n2>1e-24)
        cost=xp.where(inside,((project-p)**2).sum(-1),float('inf'));best=project
        for left,right in ((a,b),(b,c),(c,a)):
            edge=right-left;t=xp.clip(((p-left)*edge).sum(-1)/floor((edge*edge).sum(-1)),0,1)
            q=left+t[...,None]*edge;candidate=((q-p)**2).sum(-1);better=candidate<cost
            best=xp.where(better[...,None],q,best);cost=xp.minimum(cost,candidate)
        idx=cost.argmin(1);rows=list(range(len(p)))
        targets.append(best[rows,idx]);indices.append(idx);distances.append(xp.sqrt(cost[rows,idx]))
    result=tuple(xp.cat(items,dim=0).cpu().numpy() for items in (targets,indices,distances))
    last_backend='cuda_float64_batched'
    return result
