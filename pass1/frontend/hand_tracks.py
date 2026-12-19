"""One normalization for each selected hand, including genuinely empty predictions."""
import hashlib
from pathlib import Path


def export_hand(result,timeline,output):
    import numpy as np
    def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    with np.load(result,allow_pickle=False) as z:
        ids=np.array([int(str(x)) for x in z['frame_names']],dtype=np.int64)
        joints=np.asarray(z['joints'],float) if 'joints' in z else np.empty((0,25,3))
        trans=np.asarray(z['cam_t'],float) if 'cam_t' in z else np.empty((0,3))
    with np.load(timeline,allow_pickle=False) as z:
        source_ids=z['source_frame_id'];pts=z['pts_s']
    if len(set(ids))!=len(ids) or not set(ids)<=set(source_ids):raise ValueError('prediction frame identity mismatch')
    if joints.shape!=(len(ids),25,3) or trans.shape!=(len(ids),3):raise ValueError('SOMA shape mismatch')
    n=len(source_ids);full=np.full((n,25,3),np.nan);present=np.zeros(n,bool)
    lookup={int(frame):i for i,frame in enumerate(source_ids)}
    rows=np.array([lookup[int(frame)] for frame in ids],dtype=int)
    full[rows]=joints+trans[:,None,:];present[rows]=True
    valid=present&np.isfinite(full).all((1,2))
    np.savez_compressed(output,source_frame_id=source_ids,pts_s=pts,joints_camera=full,
        prediction_present=present,geometry_finite=valid,world_valid=np.zeros(n,bool),
        raw_q_accepted_mask=np.zeros(n,bool))
    return dict(frames=n,prediction_frames=int(present.sum()),finite_frames=int(valid.sum()),
        raw_result_sha256=sha(result),normalized_sha256=sha(output),
        coordinate_frame='camera x-right y-down z-forward',
        scale='EgoHand learned body scale conditioned on estimated intrinsics; unverified',
        contact_labels=False,metric_scale_verified=False,world_valid=False,
        missing_frames='NaN; no interpolation',physics_validated=False)
