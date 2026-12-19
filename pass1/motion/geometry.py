"""Explicit relative-motion and pixel-frame mathematics; no object presets."""
import numpy as np
from .contracts import require,se3


def pixel_transform(original_wh, model_wh, crop=None):
    w,h=original_wh;x0,y0,x1,y1=crop or [0,0,w,h]
    sx,sy=np.asarray(model_wh,float)/[x1-x0,y1-y0]
    # OpenCV resize's pixel-center convention, matching official video_io.
    return np.array([[sx,0,sx*(.5-x0)-.5],[0,sy,sy*(.5-y0)-.5],[0,0,1.]])


def apply_transform(matrix, points):
    return points@matrix[:3,:3].T+matrix[:3,3]


def conjugate(similarity, motion):
    a=np.asarray(similarity,float)
    require(a.shape==(4,4) and np.isfinite(a).all() and np.allclose(a[3],[0,0,0,1]),'Invalid Sim(3)')
    s=np.cbrt(np.linalg.det(a[:3,:3]));require(s>0,'Sim(3) needs positive scale')
    q=a[:3,:3]/s;require(np.allclose(q.T@q,np.eye(3),atol=1e-7),'Sim(3) contains shear')
    result=a@se3(motion)@np.linalg.inv(a)
    return se3(result)


def absolute_seed(relative_u, anchor_f, alpha):
    require(np.isfinite(alpha) and alpha>0,'Positive alpha required')
    scale=np.diag([alpha,alpha,alpha,1.])
    return conjugate(scale,relative_u)@se3(anchor_f)


def fit_transform(x,y,*,similarity=False,weights=None,policy):
    x=np.asarray(x,float);y=np.asarray(y,float)
    require(x.shape==y.shape and x.ndim==2 and x.shape[1]==3 and len(x)>=3 and
            np.isfinite(x).all() and np.isfinite(y).all(),'insufficient_support')
    w=np.ones(len(x)) if weights is None else np.asarray(weights,float)
    require(w.shape==(len(x),) and np.isfinite(w).all() and np.all(w>0),'Invalid fit weights')
    w=w/w.sum();cx=w@x;cy=w@y;xc=x-cx;yc=y-cy
    singular=np.linalg.svd(xc*np.sqrt(w[:,None]),compute_uv=False)
    require(singular[0]>policy['min_singular_value'] and singular[1]>max(policy['min_singular_value'],singular[0]*policy['min_singular_ratio']),'degenerate: collinear or collapsed support')
    u,s,vh=np.linalg.svd((xc*w[:,None]).T@yc)
    fix=np.ones(3);fix[-1]=np.sign(np.linalg.det(vh.T@u.T))
    rotation=vh.T@np.diag(fix)@u.T
    scale=float(s@fix/np.sum(w*np.sum(xc*xc,axis=1))) if similarity else 1.
    require(scale>0 and np.isfinite(scale),'degenerate: invalid similarity scale')
    transform=np.eye(4);transform[:3,:3]=scale*rotation;transform[:3,3]=cy-scale*rotation@cx
    residual=np.linalg.norm(apply_transform(transform,x)-y,axis=1)
    return transform,residual


def robust_fit(x,y,*,similarity=False,weights=None,policy):
    # Deterministic trimmed refits; a rejected sample remains in diagnostics.
    selected=np.ones(len(x),bool)
    for _ in range(policy['iterations']):
        transform,_=fit_transform(x[selected],y[selected],similarity=similarity,
            weights=weights[selected] if weights is not None else None,policy=policy)
        residual=np.linalg.norm(apply_transform(transform,x)-y,axis=1)
        med=np.median(residual[selected]);mad=np.median(abs(residual[selected]-med))
        keep=residual<=med+max(policy['mad_multiplier']*policy['mad_to_sigma']*mad,policy['residual_floor'])
        if np.array_equal(keep,selected) or keep.sum()<3:break
        selected=keep
    transform,_=fit_transform(x[selected],y[selected],similarity=similarity,
        weights=weights[selected] if weights is not None else None,policy=policy)
    residual=np.linalg.norm(apply_transform(transform,x)-y,axis=1)
    return transform,residual,selected


def project_world(points,camera_to_world,k,*,min_depth):
    local=(points-camera_to_world[:3,3])@camera_to_world[:3,:3]
    valid=np.isfinite(local).all(1)&(local[:,2]>min_depth)
    uv=np.full((len(local),2),np.nan)
    projected=local[valid]@k.T;uv[valid]=projected[:,:2]/projected[:,2:]
    return uv,valid


def interpolate_se3(first, last, fraction):
    """Lie-group geodesic T0 exp(u log(T0^-1 T1)), including translation coupling."""
    from scipy.spatial.transform import Rotation
    first=se3(first);last=se3(last)
    relative=np.linalg.inv(first)@last
    omega=Rotation.from_matrix(relative[:3,:3]).as_rotvec()
    def jacobian(vector):
        theta=np.linalg.norm(vector)
        x,y,z=vector;skew=np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
        if theta<np.sqrt(np.finfo(float).eps):
            return np.eye(3)+.5*skew+skew@skew/6
        return np.eye(3)+(1-np.cos(theta))/theta**2*skew+(theta-np.sin(theta))/theta**3*(skew@skew)
    velocity=np.linalg.solve(jacobian(omega),relative[:3,3])
    step=np.eye(4);step[:3,:3]=Rotation.from_rotvec(float(fraction)*omega).as_matrix()
    step[:3,3]=jacobian(float(fraction)*omega)@(float(fraction)*velocity)
    return se3(first@step)


def fill_poses(poses, valid, times):
    """Interpolate only between evidence anchors; endpoint holds are marked outside."""
    poses=np.asarray(poses,float).copy();valid=np.asarray(valid,bool);times=np.asarray(times,float)
    require(poses.shape==(len(times),4,4) and valid.shape==times.shape and times.ndim==1
            and np.isfinite(times).all() and np.all(np.diff(times)>0),'Invalid dense pose clock or masks')
    ids=np.flatnonzero(valid)
    require(len(ids)>0,'No finite pose anchor for trajectory initialization')
    se3(poses[ids]);span=np.zeros(len(times));outside=np.zeros(len(times),bool)
    for i in np.flatnonzero(~valid):
        insertion=np.searchsorted(ids,i)
        if insertion==0 or insertion==len(ids):
            nearest=ids[0] if insertion==0 else ids[-1]
            poses[i]=poses[nearest];span[i]=abs(times[i]-times[nearest]);outside[i]=True
        else:
            a,b=ids[insertion-1:insertion+1];span[i]=times[b]-times[a]
            poses[i]=interpolate_se3(poses[a],poses[b],(times[i]-times[a])/span[i])
    return poses,span,outside
