"""Reuse the installed project's audited vector backend without editing it."""
from pathlib import Path
import inspect
import sys
import numpy as np
from .common import GateError, sha256
from .reused.geometry import align_anatomical_frame
from .reused.scaling import make_scale_factors, apply_scales


def vector_reference(binding, a, settings):
    workspace=Path(settings['project_workspace']).resolve()
    sys.path.insert(0,str(workspace/'hand/src'))
    try:
        from egodex_sharpa.backend import DexRetargetingBackend
    finally:
        sys.path.pop(0)
    q=[];reports={}
    for h in binding.hands:
        side=h['side'];index=h['source_index']
        config=workspace/f'hand/configs/egodex_{side}.yml'
        urdf_dir=workspace/f'hand/vendor/sharpa-vision-retargeting-sdk-main/sharpa-urdf-usd-xml/wave_01/{side}_sharpa_wave'
        backend=DexRetargetingBackend(config,urdf_dir)
        if list(backend.joint_names)!=h['joint_names']:
            raise GateError('project_backend_joint_order_mismatch',pending=True)
        # Upstream expands NLopt bounds by 1e-3 rad by default. Use the audited
        # scene intersection exactly, in optimizer target order, before solving.
        engine=backend.engine
        full_limits=np.asarray(engine.optimizer.robot.joint_limits).copy()
        for i,name in enumerate(backend.joint_names):
            j=list(engine.joint_names).index(name)
            lo=max(full_limits[j,0],h['lower'][i]);hi=min(full_limits[j,1],h['upper'][i])
            if hi<=lo:raise GateError('inconsistent_project_model_joint_limits',pending=True)
            full_limits[j]=[lo,hi]
        engine.joint_limits=full_limits[engine.optimizer.idx_pin2target]
        engine.optimizer.set_joint_limit(engine.joint_limits,epsilon=0.)
        points=align_anatomical_frame(a['keypoints'][:,index],side)
        palm,fingers=backend.robot_reference_lengths(side)
        scales=make_scale_factors(points,a['valid'][:,index],palm,fingers)
        points=apply_scales(points,scales)
        backend.reset()
        values=np.stack([backend.retarget(frame) for frame in points])
        q.append(values)
        reports[side]={'palm':scales.palm,'fingers':scales.fingers,
            'config_sha256':sha256(config),'urdf_sha256':sha256(urdf_dir/f'{side}_sharpa_wave_with_wrist.urdf'),
            'backend_sha256':sha256(inspect.getfile(DexRetargetingBackend)),
            'constraint_adapter':'W01 compiled limits intersect URDF; NLopt epsilon=0 before optimization',
            'vector_error_p95_m':float(np.quantile([backend.vector_errors(v,p) for v,p in zip(values,points)],.95)),
            'world_tip_error_target':'original unscaled observed human tips; reported independently'}
    return np.concatenate(q,axis=1),reports
