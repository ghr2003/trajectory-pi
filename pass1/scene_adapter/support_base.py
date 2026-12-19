"""Construct a bounded planar collision footprint from an explicitly reviewed support."""

from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull, QhullError


def validate_review(record, frames):
    if (not isinstance(record,dict) or set(record)!={'source_frames','evidence'}
            or not isinstance(record['evidence'],str) or not record['evidence'].strip()):
        raise ValueError('support_base requires source_frames and RGB evidence of stable, flat support')
    reviewed=record['source_frames']
    if (not isinstance(reviewed,list) or not reviewed
            or any(type(frame) is not int or frame not in frames for frame in reviewed)
            or int(frames[0]) not in reviewed or reviewed!=sorted(set(reviewed))):
        raise ValueError('support_base must include the first source frame and ordered supporting frames')


def _write_hull(path, vertices):
    hull=ConvexHull(vertices)
    indices={int(index):i for i,index in enumerate(hull.vertices,1)}
    with path.open('x') as stream:
        for vertex in vertices[hull.vertices]:
            stream.write('v '+' '.join(format(value,'.17g') for value in vertex)+'\n')
        for face,equation in zip(hull.simplices,hull.equations):
            a,b,c=vertices[face]
            if np.cross(b-a,c-a)@equation[:3]<0:
                face=face[[0,2,1]]
            stream.write('f '+' '.join(str(indices[int(index)]) for index in face)+'\n')


def planar_contact_parts(parts, vertices, normal, center, max_height, min_margin, output):
    """Flatten the smallest collision band with a statically supported carrier COM.

    Points above the band, original geometry assets, and inertial properties
    stay outside this operation. The author supplies the source evidence for
    using the reconstructed work-surface plane as the base orientation.
    """
    if not parts or len(parts)!=len(vertices):
        raise ValueError('A planar support base requires the original convex decomposition')
    points=np.concatenate(vertices)
    height=points@normal
    floor=float(height.min())
    # The footprint must come from material below the original COM.
    upper=min(floor+max_height,float(center@normal))
    candidates=np.unique(height[height<upper])
    axis=np.eye(3)[np.argmin(np.abs(normal))]
    tangent=np.cross(normal,axis)
    tangent/=np.linalg.norm(tangent)
    coordinates=(points-center)@np.stack((tangent,np.cross(normal,tangent)),axis=1)
    def margin_at(level):
        selected=coordinates[height<=level]
        if len(selected)<3 or np.linalg.matrix_rank(selected-selected[0])<2:
            return -np.inf
        try:
            return float(-ConvexHull(selected).equations[:,-1].max())
        except QhullError as exc:
            raise ValueError('Could not resolve a finite planar collision footprint for the source support base') from exc

    achievable = margin_at(candidates[-1]) if len(candidates) else -np.inf
    if achievable < min_margin:
        raise ValueError('The bounded bottom collision band cannot provide stable support for the original carrier '
                         f'center of mass: available margin {achievable:.6g} m; required {min_margin:.6g} m')
    low,high=0,len(candidates)-1
    while low<high:
        mid=(low+high)//2
        if margin_at(candidates[mid])>=min_margin:
            high=mid
        else:
            low=mid+1
    level=float(candidates[low])
    output=Path(output)
    output.mkdir(exist_ok=False)
    adjusted=[]
    result=[]
    for path,verts in zip(parts,vertices,strict=True):
        h=verts@normal
        affected=(h<=level)&(h>floor)
        if not np.any(affected):
            result.append(path)
            continue
        replacement=verts.copy()
        replacement[affected]-=(h[affected]-floor)[:,None]*normal
        dest=output/Path(path).name
        if np.linalg.matrix_rank(replacement-replacement[0])<3:
            raise ValueError('Support-base correction would collapse a collision part')
        _write_hull(dest,replacement)
        adjusted.append(dict(source=Path(path).name,destination=str(dest),modified_vertices=int(affected.sum())))
        result.append(dest)
    return result,dict(
        method='source_reviewed_planar_collision_base',
        local_support_normal=normal.tolist(),lower_plane_local_m=floor,band_height_m=level-floor,
        original_carrier_center_m=center.tolist(),center_of_mass_support_margin_m=margin_at(level),
        requested_margin_m=min_margin,maximum_available_margin_m=achievable,
        modified_parts=adjusted)
