"""Image ownership and source-clock hand interaction evidence."""
import subprocess

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import FINGER_GROUPS, finger_sample_pairs, project


def photo_grid_size(width, height, max_side):
    scale = min(1.,max_side/max(width,height))
    return max(2,round(width*scale)),max(2,round(height*scale))


def original_rgb(video, width, height, frames, size):
    """Decode exact presentation-order RGB before resizing to the fitting grid."""
    output = np.empty((frames,size[1],size[0],3),np.uint8)
    command = ['ffmpeg','-nostdin','-v','error','-noautorotate','-threads','1','-i',str(video),
               '-map','0:v:0','-vsync','0','-threads','1','-f','rawvideo','-pix_fmt','rgb24','pipe:1']
    with subprocess.Popen(command,stdout=subprocess.PIPE) as decode:
        for i in range(frames):
            raw = decode.stdout.read(width*height*3)
            if len(raw)!=width*height*3:
                raise ValueError('RGB video does not cover the prepared source clock and image grid')
            rgb = np.frombuffer(raw,dtype=np.uint8).reshape(height,width,3)
            output[i] = rgb if size==(width,height) else cv2.resize(rgb,size,interpolation=cv2.INTER_AREA)
        if decode.stdout.read(1) or decode.wait()!=0:
            raise ValueError('RGB source decode and prepared frame count disagree')
    return output


def photo_ownership(mask, hands, others, size):
    """Use only image pixels uniquely owned by the object."""
    owned = mask & ~hands
    for other in others:
        owned &= ~other
    if owned.shape==size[::-1]:
        return owned
    coverage = cv2.resize(owned.astype(np.float32),size,interpolation=cv2.INTER_AREA)
    return coverage>=1-np.finfo(np.float32).eps


def distance_to_mask(mask):
    return cv2.distanceTransform((~mask).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)


def motion_support(arrays, k, scale, spatial_sigma):
    """Use observed same-asset MoSE3 motion as evidence, not a contact label."""
    confidence=arrays[f'motion_confidence_{k}']
    rotation=Rotation.from_rotvec(arrays[f'initial_pose_{k}'][:,:3])
    translation=arrays[f'initial_pose_{k}'][:,3:]
    if len(translation)<2:
        return np.zeros_like(confidence)
    radius=np.linalg.norm(np.ptp(arrays[f'mesh_{k}'],axis=0))*scale/2
    # Rotation and translation both contribute to the observed surface displacement.
    angular=(rotation[1:]*rotation[:-1].inv()).magnitude()*radius
    change=np.linalg.norm(np.diff(translation,axis=0),axis=-1)+angular
    extent=np.maximum(np.r_[0.,change],np.r_[change,0.])
    return confidence*extent/(extent+spatial_sigma)


def interaction_scope(interaction, side, frame, regions):
    scoped=interaction.get('phases_by_hand',{})
    phases=scoped.get(side,interaction.get('phases',[]) if side==interaction['hand'] else [])
    active=[p for p in phases if p['source_frames'][0]<=frame<=p['source_frames'][1]]
    if not active:
        return 1.,{}
    weight=0.;targets={}
    for phase in active:
        mode=phase.get('mode')
        if mode=='free':
            continue
        first,last=phase['source_frames']
        phase_weight=(last-frame)/max(last-first,1) if mode=='release' else 1.
        weight=max(weight,phase_weight)
        for region,row in phase.get('regions',{}).items():
            region='little' if region=='pinky' else region
            if region in regions and row.get('target'):
                targets.setdefault(region,set()).add(row['target'])
    return weight,targets


def contact_evidence(arrays, observations, hands, masks, assets, interaction, pixel_sigma, spatial_sigma):
    """Associate visible hand samples with one locally supported object per source frame."""
    regions=[region for region in FINGER_GROUPS for _ in finger_sample_pairs(region)]
    pairs=np.asarray([pair for region in FINGER_GROUPS for pair in finger_sample_pairs(region)],dtype=np.int64)
    sample_count=len(pairs)
    sides=arrays['hand_sides']
    frames=arrays['frame_id']
    n=len(frames)
    width,height=arrays['image_size_wh']
    motion=np.stack([motion_support(arrays,k,asset['scale_seed'],spatial_sigma) for k,asset in enumerate(assets)])
    scores=np.zeros((n,len(sides),len(assets),sample_count))
    explicit=np.zeros_like(scores,dtype=bool)
    rows={(obs['object'],obs['time']):index for index,obs in enumerate(observations)}
    for ti,frame in enumerate(frames):
        frame=int(frame)
        owned={k:masks[asset['id']][frame] for k,asset in enumerate(assets) if (k,ti) in rows}
        if not owned:
            continue
        distances={k:distance_to_mask(mask) for k,mask in owned.items()}
        for h,side in enumerate(sides):
            own=hands[side][ti]
            if not arrays['hands_valid'][h,ti] or not own.any():
                continue
            scope,targets=interaction_scope(interaction,side,frame,regions)
            if scope==0:
                continue
            # The cross-frame contact loss consumes these same linear points in 3D.
            hand_points=arrays['hands'][h,ti,pairs].mean(1)
            uv=project(hand_points,arrays['K'])
            inside=(hand_points[:,2]>0)&(uv>=0).all(-1)&(uv<=[width-1,height-1]).all(-1)
            xx,yy=np.rint(np.clip(uv,[0,0],[width-1,height-1])).astype(int).T
            hand_dist=distance_to_mask(own)[yy,xx]
            for k,object_dist in distances.items():
                asset=assets[k];name=asset['id']
                confirmed=np.array([name in targets.get(region,()) for region in regions])
                permitted=np.array([region not in targets for region in regions])|confirmed
                if asset['static']:
                    permitted &= confirmed
                separation=object_dist[own].min()
                target_distance=object_dist[yy,xx]
                pixels=(separation<=pixel_sigma)&(target_distance<=pixel_sigma)&(hand_dist<=pixel_sigma)
                confidence=np.exp(-.5*(target_distance**2+hand_dist**2+separation**2)/pixel_sigma**2)
                scores[ti,h,k]=scope*confidence*(inside&permitted&pixels)
                explicit[ti,h,k]=confirmed

    # Brief ambiguous passes in front of an unrelated object are not anchors.
    # Without an explicit interaction, require adjacent evidence or observed motion.
    seen=scores>0
    neighbor=np.zeros_like(seen)
    neighbor[1:] |= seen[:-1];neighbor[:-1] |= seen[1:]
    support=explicit|neighbor|(motion.T[:,None,:,None]>0)
    scores*=support
    scores*=np.where(explicit,1.,.5+.5*motion.T[:,None,:,None])
    best=scores.max(axis=2,keepdims=True)
    unique=(scores==best).sum(axis=2,keepdims=True)==1
    scores=np.where((scores==best)&unique,scores,0.)

    contacts=[]
    indices=[]
    weights=[]
    for ti,h,k in np.argwhere(scores.any(-1)):
        values=scores[ti,h,k]
        indices.append([h,k,ti,rows[k,ti]])
        weights.append(values)
        contacts.append(dict(hand=str(sides[h]),object=assets[k]['id'],time=int(ti),source_frame=int(frames[ti]),
                             sampled_regions=sorted({regions[i] for i in np.flatnonzero(values)}),
                             evidence='same-frame visible RGB masks and projected hand samples',
                             phase_supported=bool((explicit[ti,h,k] & (values>0)).any()),
                             motion_support=float(motion[k,ti])))
    return contacts, dict(contact_sample_pairs=pairs,
                          contact_indices=np.asarray(indices,dtype=np.int64).reshape(-1,4),
                          contact_weights=np.asarray(weights,dtype=float).reshape(-1,sample_count))
