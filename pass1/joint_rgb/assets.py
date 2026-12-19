"""Bake one common learned length unit into immutable mesh copies."""
import argparse,json
from pathlib import Path
import numpy as np
from .io import load_npz,sha
from .geometry import read_obj
from .appearance import transform_obj


def export_assets(prepared,run,output):
    prepared=Path(prepared);run=Path(run);out=Path(output);out.mkdir(parents=True,exist_ok=False)
    m=json.loads((prepared/'INPUT.json').read_text());r=json.loads((run/'RESULT.json').read_text());s=load_npz(run/'JOINT_SCENE.npz')
    if r['prepared_manifest_sha256']!=sha(prepared/'INPUT.json') or r['arrays_sha256']!=sha(run/'JOINT_SCENE.npz'):raise ValueError('scene binding changed')
    assets=[]
    for k,obj in enumerate(m['objects']):
        if sha(obj['mesh'])!=obj['mesh_sha256']:raise ValueError('source mesh changed')
        v,f=read_obj(obj['mesh']);v=(v-np.array(obj['mesh_center']))*s['object_scale'][k]
        path=out/(obj['id']+'.obj')
        appearance = transform_obj(obj['mesh'],path,s['object_scale'][k],obj['mesh_center'])
        assets.append(dict(id=obj['id'],path=str(path.resolve()),sha256=sha(path),source_mesh_sha256=obj['mesh_sha256'],
            source_mesh_center=obj['mesh_center'],uniform_scale=float(s['object_scale'][k]),
            bounds=[v.min(0).tolist(),v.max(0).tolist()],faces=len(f),vertices=len(v),appearance=appearance,
            object_frame='centered scaled mesh; identical to T_world_object and relative-reference origin'))
    record=dict(schema='joint_rgb_scene_assets_v1',source_video_sha256=m['source']['video_sha256'],
        joint_result_sha256=sha(run/'RESULT.json'),objects=assets,units='estimated_m',metric_scale_verified=False,
        topology_preserved=True,physics_validated=False,hand_scale_basis=m['metric_scale_basis'],
        source_world_coordinates_required=False,pending_relations=r['pending_relations'])
    (out/'ASSETS.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n');return record


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--run',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    print(json.dumps(export_assets(a.input,a.run,a.output),ensure_ascii=False,indent=2))
