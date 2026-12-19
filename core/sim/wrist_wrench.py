"""World wrench at each floating wrist origin from its bound 6-DoF wrist drive or weld reaction."""
import numpy as np
import mujoco


def resolve_wrist_site_actuators(model, body_id, driver_body_id=None):
    """Find 6-DoF site+refsite wrist actuators driving `body_id` from a mocap driver body."""
    body = int(body_id)
    driver = None if driver_body_id is None else int(driver_body_id)
    matches = []
    for aid in range(int(model.nu)):
        if int(model.actuator_trntype[aid]) != int(mujoco.mjtTrn.mjTRN_SITE):
            continue
        sid = int(model.actuator_trnid[aid, 0])
        rid = int(model.actuator_trnid[aid, 1]) if model.actuator_trnid.shape[1] > 1 else -1
        if sid < 0 or rid < 0:
            continue
        if int(model.site_bodyid[sid]) != body:
            continue
        ref_body = int(model.site_bodyid[rid])
        if driver is not None:
            if ref_body != driver:
                continue
        elif int(model.body_mocapid[ref_body]) < 0:
            continue
        matches.append(int(aid))
    return matches


def wrist_site_wrench(model, data, body_id, wrist_aids):
    """Exact world-frame force & torque (about body origin) applied by 6-DoF site+refsite actuators."""
    if not wrist_aids:
        return None
    body_pos = np.asarray(data.xpos[int(body_id)], dtype=np.float64)
    force = np.zeros(3, dtype=np.float64)
    torque = np.zeros(3, dtype=np.float64)
    for aid in wrist_aids:
        a = int(aid)
        sid = int(model.actuator_trnid[a, 0])
        rid = int(model.actuator_trnid[a, 1]) if model.actuator_trnid.shape[1] > 1 else -1
        ref_idx = rid if rid >= 0 else sid
        rot_ref = np.asarray(data.site_xmat[ref_idx], dtype=np.float64).reshape(3, 3)
        fa = float(data.actuator_force[a])
        gear = np.asarray(model.actuator_gear[a], dtype=np.float64)
        f_w = fa * (rot_ref @ gear[:3])
        t_w = fa * (rot_ref @ gear[3:]) + np.cross(np.asarray(data.site_xpos[sid], dtype=np.float64) - body_pos, f_w)
        force += f_w
        torque += t_w
    if not (np.isfinite(force).all() and np.isfinite(torque).all()):
        return None
    return force, torque


def observe(model, data, hand):
    body = int(hand['body_id'])
    name = hand['side']
    first = int(model.body_jntadr[body])
    count = int(model.body_jntnum[body])
    equality = [
        i for i in range(model.neq)
        if int(model.eq_type[i]) == int(mujoco.mjtEq.mjEQ_WELD)
        and body in (int(model.eq_obj1id[i]), int(model.eq_obj2id[i]))
    ]
    raw_aids = hand.get('wrist_aids')
    if raw_aids is not None and len(raw_aids):
        wrist_aids = [int(a) for a in raw_aids]
    else:
        driver_body = None
        if 'mocap_id' in hand and int(hand['mocap_id']) >= 0:
            for b in range(int(model.nbody)):
                if int(model.body_mocapid[b]) == int(hand['mocap_id']):
                    driver_body = b
                    break
        wrist_aids = resolve_wrist_site_actuators(model, body, driver_body)

    result = dict(
        status='unknown',
        hand=name,
        body_id=body,
        equality_ids=equality,
        frame='world',
        torque_reference='wrist_body_origin',
        position_world_m=data.xpos[body].tolist(),
        sampling='post_forward_actuator_force' if len(wrist_aids) == 6 else 'post_forward_constraint_solve',
        force_world_n=None,
        torque_world_nm=None,
        force_norm_n=None,
        torque_norm_nm=None,
    )
    if count != 1 or int(model.jnt_type[first]) != int(mujoco.mjtJoint.mjJNT_FREE):
        return dict(result, reason='Expected one wrist free joint')

    if len(wrist_aids) == 6:
        solved = wrist_site_wrench(model, data, body, wrist_aids)
        if solved is None:
            return dict(result, wrist_actuator_ids=wrist_aids, reason='Nonfinite 6-DoF wrist actuator force')
        force, torque = solved
        return dict(
            result,
            status='known',
            wrist_actuator_ids=wrist_aids,
            force_world_n=force.tolist(),
            torque_world_nm=torque.tolist(),
            force_norm_n=float(np.linalg.norm(force)),
            torque_norm_nm=float(np.linalg.norm(torque)),
            method='wrist_site_position_6dof_actuator_force_v1',
        )

    if len(equality) != 1:
        return dict(result, reason='Expected one explicitly bound weld or 6-DoF wrist drive and one wrist free joint')
    eqid = equality[0]
    rows = (np.asarray(data.efc_type) == int(mujoco.mjtConstraint.mjCNSTR_EQUALITY)) & (np.asarray(data.efc_id) == eqid)
    if not rows.any():
        return dict(result, reason='Bound weld has no active solved constraint rows')
    lam = np.where(rows, np.asarray(data.efc_force), 0.)
    generalized = np.zeros(model.nv)
    mujoco.mj_mulJacTVec(model, data, generalized, lam)
    translation = np.zeros((3, model.nv))
    rotation = np.zeros((3, model.nv))
    mujoco.mj_jacBody(model, data, translation, rotation, body)
    dof = int(model.jnt_dofadr[first])
    jacobian = np.concatenate((translation[:, dof:dof + 6], rotation[:, dof:dof + 6]), axis=0)
    try:
        wrench = np.linalg.solve(jacobian.T, generalized[dof:dof + 6])
    except np.linalg.LinAlgError:
        return dict(result, reason='Wrist spatial Jacobian is singular')
    if not np.isfinite(wrench).all():
        return dict(result, reason='Nonfinite solved weld reaction')
    return dict(
        result,
        status='known',
        force_world_n=wrench[:3].tolist(),
        torque_world_nm=wrench[3:].tolist(),
        force_norm_n=float(np.linalg.norm(wrench[:3])),
        torque_norm_nm=float(np.linalg.norm(wrench[3:])),
        constraint_rows=np.flatnonzero(rows).tolist(),
        method='weld_J_transpose_lambda_then_free_joint_spatial_jacobian_transpose_solve_v1',
    )
