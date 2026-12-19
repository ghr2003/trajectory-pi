"""Batch CAD ray witnesses on CUDA; stable ordering for catalog witness IDs."""

def exposed(vertices,faces,shell_vertices,shell_faces,centers,origin,axis,half):
    import torch as t
    if not t.cuda.is_available():raise RuntimeError('Contact surface witnesses require CUDA')
    tensor=lambda x:t.as_tensor(x,device='cuda',dtype=t.float64)
    c=tensor(centers);o=tensor(origin);ax=tensor(axis)
    station=o+((c-o)*ax).sum(-1).clamp(-float(half),float(half))[:,None]*ax
    ray=c-station;length=t.linalg.vector_norm(ray,dim=-1);ray=ray/length[:,None].clamp_min(1e-30)
    def outer(v,f):
        tri=tensor(v)[t.as_tensor(f,device='cuda',dtype=t.long)]
        a,b,c=tri.unbind(1);ab=b-a;ac=c-a
        normals=t.linalg.cross(ab,ac);areas=t.linalg.vector_norm(normals,dim=-1)
        distances=[];directions=[];eps=128*t.finfo(t.float64).eps
        for begin in range(0,len(station),32):
            r=ray[begin:begin+32,None];orig=station[begin:begin+32,None]
            p=t.linalg.cross(r.expand(-1,len(ac),-1),ac[None].expand(len(r),-1,-1))
            det=(ab[None]*p).sum(-1);valid=det.abs()>eps*areas
            inv=t.where(valid,det.reciprocal(),0.)
            d=orig-a;u=(d*p).sum(-1)*inv;q=t.linalg.cross(d,ab[None].expand(len(r),-1,-1))
            w=(q*r).sum(-1)*inv;distance=(ac[None]*q).sum(-1)*inv
            valid&=(u>=-eps)&(w>=-eps)&(u+w<=1+eps)&(distance>0)
            distance,index=t.where(valid,distance,-t.inf).max(1)
            n=normals[index]/areas[index,None].clamp_min(1e-30)
            n=t.where((n*r[:,0]).sum(-1,keepdim=True)<0,-n,n)
            distances.append(distance);directions.append(n)
        return t.cat(distances),t.cat(directions)
    hit,normals=outer(vertices,faces);cover,_=outer(shell_vertices,shell_faces)
    valid=(length>=1e-10)&t.isfinite(hit)&(~t.isfinite(cover)|(hit>cover+1e-7))
    return (station[valid]+hit[valid,None]*ray[valid]).cpu().numpy(),normals[valid].cpu().numpy()
