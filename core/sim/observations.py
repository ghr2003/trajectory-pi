"""Shared hand/object measurements; no hand-specific role or success decision."""
import numpy as np


def relations(hands, objects, contacts):
    """Measure every hand against every object from one synchronized observation.

    Contact-frame forces follow MuJoCo's geom1 -> geom2 convention. Velocities
    are at each body's origin (mjOBJ_XBODY), in world coordinates. Contact
    quantities retain the caller's sample phase; they do not establish grasp.
    """
    result = {}
    for side, hand in hands.items():
        wrist = np.asarray(hand['root_pose'])
        rotation = wrist[:3, :3]
        result[side] = {}
        for entity, obj in objects.items():
            pose = np.asarray(obj['root_pose'])
            offset = pose[:3, 3] - wrist[:3, 3]
            local = np.eye(4)
            local[:3, :3] = rotation.T @ pose[:3, :3]
            local[:3, 3] = rotation.T @ offset
            selected, force, bodies = [], np.zeros(3), set()
            owner = 'object:' + entity
            for contact in contacts:
                pair = contact['owners']
                if sorted(pair) != sorted([side, owner]):
                    continue
                selected.append(contact)
                object_index = pair.index(owner)
                # Contact frame rows are its axes expressed in world space.
                world = np.asarray(contact['frame']).reshape(3, 3).T @ np.asarray(contact['force_torque_contact'][:3])
                force += world if object_index == 1 else -world
                bodies.add(contact['bodies'][1-object_index])
            velocity = None
            if all(key in value for value in (hand, obj)
                   for key in ('linear_velocity_world_m_s', 'angular_velocity_world_rad_s')):
                velocity = rotation.T @ (np.asarray(obj['linear_velocity_world_m_s']) -
                    np.asarray(hand['linear_velocity_world_m_s']) -
                    np.cross(hand['angular_velocity_world_rad_s'], offset))
            result[side][entity] = dict(
                object_pose_in_wrist=local.tolist(),
                relative_position_rate_m_s=velocity.tolist() if velocity is not None else None,
                contact_count=len(selected),
                active_contact_count=sum(bool(c['active_constraint']) for c in selected),
                contacting_hand_bodies=sorted(bodies),
                minimum_contact_distance_m=min((c['signed_distance_m'] for c in selected), default=None),
                force_on_object_world_n=force.tolist(), custody=None)
    return result
