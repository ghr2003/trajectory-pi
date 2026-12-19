"""Bind a saved mesh frame to its layout frame before using its pose.

The installed SAM3D exporter saves glb.vertices (Y-up) to OBJ, then uses
row_vertices @ _R_YUP_TO_ZUP @ layout_matrix to build its scene. The
layout matrix alone therefore does NOT transform that saved OBJ.
"""
import numpy as np
from scipy.spatial.transform import Rotation


SAM3D_OBJ_TO_LAYOUT = np.array([[1.,0.,0.],[0.,0.,-1.],[0.,1.,0.]])
P3D_TO_ISAAC_ROW = np.array([[0.,1.,0.],[0.,0.,1.],[1.,0.,0.]])


def proper_rotation(value, name):
    r=np.asarray(value,float)
    if r.shape!=(3,3) or not np.isfinite(r).all() or not np.allclose(r.T@r,np.eye(3),atol=1e-6) or not np.isclose(np.linalg.det(r),1.,atol=1e-6):
        raise ValueError('proper rotation required: '+name)
    return r


def layout_rotation_seed(layout, definition):
    convention=definition.get('mesh_layout_convention')
    if convention not in ('sam3d_exported_obj_yup_v1','layout_local_v1'):
        raise ValueError('explicit supported mesh_layout_convention required')
    objects=layout['objects']
    # This adapter takes a per-object layout. Never bind an unrelated first row.
    if len(objects)!=1:raise ValueError('per-object layout with exactly one mesh required')
    local=objects[0]['local_to_scene'];M=np.asarray(local['matrix_4x4_row_major'],float).reshape(4,4)
    if not np.isfinite(M).all() or not np.allclose(M[:,3],[0,0,0,1],atol=1e-6):
        raise ValueError('expected finite row-vector affine layout')
    U,s,Vh=np.linalg.svd(M[:3,:3].T)
    if min(s)<=0 or not np.allclose(s,s.mean(),rtol=1e-5):raise ValueError('uniform positive layout scale required')
    rotation=proper_rotation(U@Vh,'layout')
    basis=SAM3D_OBJ_TO_LAYOUT if convention=='sam3d_exported_obj_yup_v1' else np.eye(3)
    camera=proper_rotation(definition['scene_to_camera_rotation_hypothesis'],'scene_to_camera')
    result=camera@rotation@basis
    agreement=None
    # new_quat is independently written by this exporter after transforming the
    # saved OBJ into Isaac coordinates. Check order/sign against that record.
    if convention=='sam3d_exported_obj_yup_v1' and local.get('new_quat') is not None:
        q=np.asarray(local['new_quat'],float)
        if q.shape!=(4,) or not np.isfinite(q).all() or not np.isclose(np.linalg.norm(q),1.,atol=1e-5):raise ValueError('invalid new_quat')
        exported=Rotation.from_quat(q[[1,2,3,0]]).as_matrix()
        agreement=float(np.max(np.abs(result-camera@P3D_TO_ISAAC_ROW@exported)))
        if agreement>1e-5:raise ValueError('saved OBJ/layout frame disagrees with exporter new_quat')
    return result,dict(convention=convention,mesh_to_layout_rotation=basis.tolist(),
        scene_to_camera_rotation=camera.tolist(),exported_quaternion_max_abs_error=agreement,
        layout_translation_used=False,layout_scale_used=False)
