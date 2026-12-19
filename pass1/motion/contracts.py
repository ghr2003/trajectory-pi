"""Small receipts, exact identities and bounded numeric products for motion tools."""
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np

RAW = 'trajectory.motion_raw.v1'
PRIOR = 'trajectory.object_motion_prior.v2'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    temporary.replace(path)


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(8<<20),b''):digest.update(chunk)
    return digest.hexdigest()


def binding(path):
    path=Path(path).resolve()
    return dict(path=str(path),sha256=sha(path))


def checked(entry):
    require(isinstance(entry,dict) and {'path','sha256'}<=set(entry),'Expected path/sha256 binding')
    path=Path(entry['path'])
    require(path.is_absolute() and path.is_file() and sha(path)==entry['sha256'],
            'source_binding_mismatch: changed or missing file '+str(path))
    return path


def fields(value, allowed, required=()):
    require(isinstance(value,dict) and not set(value)-set(allowed) and set(required)<=set(value),
            'Unknown or missing fields: '+str(set(value) if isinstance(value,dict) else type(value)))


def positive(value, name, *, integer=False):
    require(type(value) is int if integer else type(value) in (int,float),name+' has invalid type')
    require(np.isfinite(value) and value>0,name+' must be finite and positive')
    return value


def frame_ids(value, count=None):
    require(isinstance(value,list) and len(value)>=2 and all(type(i) is int for i in value)
            and value[0]>=0 and all(a<b for a,b in zip(value,value[1:])), 'invalid_sampling: ordered unique frames required')
    require(count is None or value[-1]<count,'invalid_sampling: frame outside video')
    return value


def se3(value):
    a=np.asarray(value)
    require(a.shape[-2:]==(4,4) and a.dtype.kind in 'fi' and np.isfinite(a).all(),'Invalid finite SE(3) shape')
    r=a[...,:3,:3]
    require(np.allclose(a[...,3,:],[0,0,0,1],atol=1e-6,rtol=0) and
            np.allclose(r.swapaxes(-1,-2)@r,np.eye(3),atol=2e-4,rtol=0) and
            np.allclose(np.linalg.det(r),1,atol=2e-4,rtol=0),'Invalid SE(3) rotation or homogeneous row')
    return a


def arrays(entry, max_bytes=1<<30):
    path=checked(entry)
    with zipfile.ZipFile(path) as archive:
        require(sum(i.file_size for i in archive.infolist())<=max_bytes,'resource_limit: numeric product exceeds byte budget')
    with np.load(path,allow_pickle=False) as data:
        result={k:data[k] for k in data.files}
    require(all(v.dtype.kind!='O' for v in result.values()),'Object dtype is forbidden')
    return result


def validate_raw(manifest, data):
    require(manifest.get('schema')==RAW and manifest.get('status')=='complete','Incomplete raw motion')
    ids=frame_ids(manifest['sampling']['source_frame_ids'],manifest['source']['frame_count'])
    q=manifest['sampling']['query_idx'];require(type(q) is int and 0<=q<len(ids),'Invalid query index')
    require(ids[q]==manifest['sampling']['query_source_frame_id'],'Query/frame mismatch')
    pts=np.asarray(manifest['sampling']['pts_s'])
    require(pts.shape==(len(ids),) and np.isfinite(pts).all() and np.all(np.diff(pts)>0),'timeline_mismatch')
    w,h=manifest['preprocess']['model_size_wh'];shape=(len(ids),h,w)
    require(data['images'].shape==(*shape,3) and data['images'].dtype==np.uint8,'Invalid images')
    for key,tail in [('tracks',(3,)),('visibility',()),('rigidity_emb',(16,))]:
        require(data[key].shape==(*shape,*tail) and data[key].dtype.kind=='f','Invalid raw '+key)
    require(data['camera_poses'].shape==(len(ids),4,4),'Invalid camera poses');se3(data['camera_poses'])
    k=data['intrinsics'];require(k.shape==(3,3) and np.isfinite(k).all() and k[0,0]>0 and k[1,1]>0,'Invalid raw K')
    require(data['query_idx'].shape==() and int(data['query_idx'])==q,'Query array differs')
    require(manifest['coordinates']['units']=='mose3_native' and
            manifest['coordinates']['metric_scale_verified'] is False,'Raw scale is not calibrated')
    dense={'se3_quat','se3_trans','se3_valid'}
    if dense & set(data):
        require(dense<=set(data),'Incomplete dense SE(3) product')
        valid=data['se3_valid']
        require(valid.shape==shape and valid.dtype==np.bool_,'Invalid dense validity')
        for key,n in [('se3_quat',4),('se3_trans',3)]:
            require(data[key].shape==(*shape,n) and np.isfinite(data[key][valid]).all(),'Invalid dense '+key)
        require(np.allclose(np.linalg.norm(data['se3_quat'][valid],axis=-1),1,atol=2e-4,rtol=0),'Invalid dense unit quaternion')
    return data


def load_raw(receipt, video_sha):
    result=read(checked(receipt))
    require(result.get('schema')=='video_only_extraction_v1' and result.get('status')=='complete'
            and result.get('tool')=='motion' and result.get('video_sha256')==video_sha,'Wrong motion extraction source or status')
    manifest=read(checked(result['artifacts']['motion_manifest']))
    require(manifest['source']['video']['sha256']==video_sha,'Raw motion belongs to another video')
    checked(manifest['source']['video']);clock=arrays(manifest['source']['timeline'])
    count=manifest['source']['frame_count'];ids=manifest['sampling']['source_frame_ids']
    require(np.array_equal(clock['source_frame_id'],np.arange(count)) and clock['pts_s'].shape==(count,)
            and np.isfinite(clock['pts_s']).all() and np.all(np.diff(clock['pts_s'])>0),'timeline_mismatch: full source clock')
    frame_ids(ids,count)
    require(np.allclose(clock['pts_s'][ids],manifest['sampling']['pts_s'],atol=1e-9,rtol=0),'timeline_mismatch: sampled PTS')
    for key in ('source_manifest','weights_manifest'):
        checked(manifest['producer'][key])
    data=arrays(manifest['products']['predictions'],manifest['execution']['max_output_bytes'])
    return manifest,validate_raw(manifest,data)


def validate_prior_arrays(data):
    ids=data['source_frame_id'];n=len(ids)
    require(ids.dtype.kind in 'iu' and ids.ndim==1,'Invalid prior frame IDs');frame_ids(ids.tolist())
    require(data['pts_s'].shape==(n,) and np.isfinite(data['pts_s']).all() and np.all(np.diff(data['pts_s'])>0),'timeline_mismatch')
    require(data['query_source_frame_id'].shape==() and int(data['query_source_frame_id']) in ids,'Invalid prior query')
    for k in ('fit_valid','supported'):
        require(data[k].shape==(n,) and data[k].dtype==np.bool_,'Invalid motion validity')
    fit=data['fit_valid'];supported=data['supported'];transforms=data['D_U_from_query']
    require(transforms.shape==(n,4,4) and not np.any(supported & ~fit),'Invalid prior support implication')
    require(np.isnan(transforms[~fit]).all(),'Invalid fits must have NaN matrices')
    if fit.any():se3(transforms[fit])
    for k in ('support_count','residual_over_extent','status_code'):
        require(data[k].shape==(n,),'Invalid prior diagnostics')
    require(data['support_count'].dtype.kind in 'iu' and np.all(data['support_count']>=0),'Invalid support counts')
    require(data['status_code'].dtype.kind in 'US','Invalid status codes')
    points=data['query_point_ids'];p=len(points)
    require(points.ndim==1 and points.dtype.kind in 'iu' and p>0 and len(set(points.tolist()))==p,
            'Invalid persistent query point identity')
    require(data['query_uv_original'].shape==(p,2) and np.isfinite(data['query_uv_original']).all(),
            'Invalid original query pixels')
    require(data['tracks_U'].shape==(n,p,3) and data['track_valid'].shape==(n,p)
            and data['track_valid'].dtype==np.bool_,'Invalid material point tracks')
    require(np.isfinite(data['tracks_U'][data['track_valid']]).all(),'Valid track point must be finite')
    for key,shape in [('track_confidence',(n,p)),('pose_confidence',(n,))]:
        weight=data[key]
        require(weight.shape==shape and np.isfinite(weight).all() and np.all((weight>=0)&(weight<=1)),
                'Invalid motion confidence weight: '+key)
    require(not np.any(data['track_confidence'][~data['track_valid']]),'Missing points must have zero weight')
    require(not np.any(data['pose_confidence'][~fit]),'Invalid rigid fit must have zero weight')
    require(data['reprojection_error_px'].shape==(n,),'Invalid reprojection diagnostics')
    return data
