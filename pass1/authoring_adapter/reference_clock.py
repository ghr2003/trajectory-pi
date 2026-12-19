"""Source IDs and review times from the immutable ReferenceBundle arrays."""
import math
import numpy as np


def validate_clock_tolerance(value):
    if (not isinstance(value,dict) or set(value)!={'time_s','progress'}
            or any(type(v) not in (int,float) or not math.isfinite(v) or v<=0 for v in value.values())):
        raise ValueError('Declare explicit positive clock_tolerance.time_s and clock_tolerance.progress')
    return value


def knot_index(values, value, tolerance):
    array=np.asarray(values,float);distance=np.abs(array-float(value));indices=np.flatnonzero(distance<=tolerance)
    if len(indices)!=1:raise ValueError('Clock value does not uniquely identify a reference knot within declared tolerance')
    return int(indices[0])


def review_knots(bundle):
    from scene_adapter.contact_geometry import reference_arrays
    _,source,reference=reference_arrays(bundle)
    times=np.asarray(reference['timestamps'],float);times=times-times[0]
    frames=source['source_frame'];progress=times/times[-1]
    if (len(times)<2 or not np.isfinite(times).all() or np.any(np.diff(times)<=0)
            or frames.dtype.kind not in 'iu' or frames.shape!=times.shape or np.any(np.diff(frames)<=0)):
        raise ValueError('ReferenceBundle requires unique ordered source frames and reference times')
    return [dict(reference_index=i,reference_time_s=float(t),reference_progress=float(p),source_frame=int(f))
            for i,(t,p,f) in enumerate(zip(times,progress,frames))]


def preview_source_mapping(bundle):
    return [dict(reference_index=row['reference_index'],source_frame=row['source_frame'],
                 display_source_frame=row['source_frame']) for row in review_knots(bundle)]
