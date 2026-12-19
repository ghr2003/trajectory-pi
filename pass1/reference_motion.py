"""Cheap, whole-reference motion evidence. No rendering, dynamics or automatic acceptance."""
import numpy as np


def summarize(times, frames, hands, objects):
    t=np.asarray(times,float);f=np.asarray(frames)
    if t.ndim!=1 or len(t)<2 or len(f)!=len(t) or not np.isfinite(t).all() or np.any(np.diff(t)<=0):
        raise ValueError('Reference diagnostics require one complete increasing source clock')
    def source_ids(values):return [None if v is None else int(v) for v in values]
    def rank(values,unit):
        values=np.asarray(values,float)
        good=np.flatnonzero(np.isfinite(values))
        order=good[np.argsort(values[good])[-min(8,len(good)):][::-1]]
        return dict(unit=unit,median=float(np.median(values[good])) if len(good) else None,
                    intervals=[dict(reference_indices=[int(i),int(i+1)],source_frames=source_ids(f[i:i+2]),time_s=[float(t[i]),float(t[i+1])],
                                    value=float(values[i])) for i in order])
    def track(poses,q=None):
        p=np.asarray(poses,float)
        if p.shape!=(len(t),4,4):raise ValueError('Reference pose shape differs from clock')
        delta=np.diff(p[:,:3,3],axis=0)
        r=p[:-1,:3,:3].transpose(0,2,1)@p[1:,:3,:3]
        angle=np.arccos(np.clip((np.trace(r,axis1=1,axis2=2)-1)/2,-1,1))
        result=dict(invalid_source_frames=source_ids(f[~np.isfinite(p).all((1,2))]),
                    translation=rank(np.linalg.norm(delta,axis=1)*1000,'mm'),
                    translation_speed=rank(np.linalg.norm(delta,axis=1)/np.diff(t),'m/s'),
                    rotation=rank(np.rad2deg(angle),'deg'))
        if q is not None:
            q=np.asarray(q,float)
            if q.ndim!=2 or len(q)!=len(t):raise ValueError('Reference joints differ from clock')
            result['joint_change']=rank(np.max(np.abs(np.diff(q,axis=0)),axis=1),'rad')
        return result
    return dict(schema='reference_motion_diagnostics_v1',physics_steps=0,source_frames=source_ids(f),
                hands={side:track(v['poses'],v['q']) for side,v in hands.items()},
                objects={name:track(p) for name,p in objects.items()},
                instruction='Review each participating hand, object and interaction throughout the source video. '
                    'Ranked intervals locate changes; they are not automatic failures or smoothing targets. '
                    'Use source images and occlusion evidence to distinguish real motion from estimation jitter. '
                    'Reference authoring has no unaided-execution requirement.')
