"""Materialize versioned edit operations on fresh frontend products."""
from copy import deepcopy
from pathlib import Path

from scene_adapter.adapter import obj_vertices, require
from .mesh_edits import edit_mesh
from .state import validate_carrier_material_op
from .trajectory_edits import apply_edits, apply_hand_edits, apply_object_edits


def prepare_products(inputs, products, output):
    spec = inputs.document['authoring_state']['spec']
    products['semantic_grounding'] = {}
    document = inputs.document
    assets = {asset['id']: asset for asset in products['assets']['objects']}
    for entity, operations in spec['mesh_edits'].items():
        require(entity in document['entities'], 'Mesh edit requires a known entity')
        entity_spec = document['entities'][entity]
        require(entity_spec.get('collision_representation') != 'support_plane', 'Use the registered support plane for work-surface geometry')
        geom_ops = [op for op in operations if op.get('op') != 'set_carrier_material']
        material_ops = [op for op in operations if op.get('op') == 'set_carrier_material']
        if len(material_ops) > 1:
            raise ValueError(f'mesh_edits.{entity}: at most one set_carrier_material operation is permitted per entity')
        if material_ops and operations[-1].get('op') != 'set_carrier_material':
            raise ValueError(f'mesh_edits.{entity}: set_carrier_material must be ordered after geometric mesh operations')
        if geom_ops:
            asset = assets[entity_spec['asset_id']]
            source = inputs.artifact({'path': asset['path'], 'sha256': asset['sha256']})
            artifact = edit_mesh(source, Path(output) / entity / source.name, geom_ops)
            asset.update({key: artifact[key] for key in ('path', 'sha256', 'appearance')})
            entity_spec.pop('carrier_inertia', None)
            products['semantic_grounding'][entity] = artifact
        if material_ops:
            require(entity_spec.get('kind') == 'free', 'set_carrier_material requires a free entity')
            mat_op = validate_carrier_material_op(material_ops[-1], context=f'mesh_edits.{entity}')
            entity_spec.pop('carrier_inertia', None)
            if 'mass_kg' in mat_op:
                entity_spec['mass_kg'] = float(mat_op['mass_kg'])
            if (
                'part_weights' in mat_op
                or 'zones' in mat_op
                or 'default_surface_friction_scale' in mat_op
                or 'default_compliant_contact' in mat_op
            ):
                entity_spec.pop('carrier_material', None)
                mat_spec = {'default_density_weight': float(mat_op.get('default_density_weight', 1.0))}
                if 'default_surface_friction_scale' in mat_op:
                    mat_spec['default_surface_friction_scale'] = float(mat_op['default_surface_friction_scale'])
                if 'default_compliant_contact' in mat_op:
                    cc = mat_op['default_compliant_contact']
                    mat_spec['default_compliant_contact'] = None if cc is None else deepcopy(cc)
                if 'zones' in mat_op:
                    clean_zones = []
                    for zone in mat_op['zones']:
                        entry = {'bounds_m': [[float(lo), float(hi)] for lo, hi in zone['bounds_m']]}
                        if 'density_weight' in zone:
                            entry['density_weight'] = float(zone['density_weight'])
                        if 'surface_friction_scale' in zone:
                            entry['surface_friction_scale'] = float(zone['surface_friction_scale'])
                        if 'compliant_contact' in zone:
                            zcc = zone['compliant_contact']
                            entry['compliant_contact'] = None if zcc is None else deepcopy(zcc)
                        clean_zones.append(entry)
                    mat_spec['zones'] = clean_zones
                if 'part_weights' in mat_op:
                    clean_parts = []
                    for item in mat_op['part_weights']:
                        entry = {'part': str(item['part'])}
                        if 'density_weight' in item:
                            entry['density_weight'] = float(item['density_weight'])
                        if 'surface_friction_scale' in item:
                            entry['surface_friction_scale'] = float(item['surface_friction_scale'])
                        if 'compliant_contact' in item:
                            pcc = item['compliant_contact']
                            entry['compliant_contact'] = None if pcc is None else deepcopy(pcc)
                        clean_parts.append(entry)
                    mat_spec['part_weights'] = clean_parts
                if 'source_basis' in mat_op:
                    mat_spec['source_basis'] = str(mat_op['source_basis'])
                entity_spec['carrier_material_spec'] = mat_spec
            else:
                entity_spec.pop('carrier_material_spec', None)
            record = dict(products['semantic_grounding'].get(entity, {}))
            record['carrier_material'] = mat_op
            products['semantic_grounding'][entity] = record
    vertices = {}
    for name, entity_spec in document['entities'].items():
        asset = assets[entity_spec['asset_id']]
        path = inputs.artifact({'path': asset['path'], 'sha256': asset['sha256']})
        vertices[name] = obj_vertices(path)
    products['semantic_vertices'] = vertices
    products['fit']['T_world_object_raw'] = products['fit']['T_world_object'].copy()
    for hand in products['hands'].values():
        hand['wrist_raw_video'] = hand['wrist'].copy()
        hand['wrist_video'] = hand['wrist'].copy()
        hand['q_raw_retarget'] = hand['q'].copy()
    return spec


def materialize_trajectories(spec, document, products, *, joint_limits=None):
    apply_edits(spec, document, products, joint_limits=joint_limits)


def materialize_object_trajectories(spec, document, products):
    return apply_object_edits(spec, document, products)


def materialize_hand_trajectories(spec, document, products, originals, *, joint_limits=None):
    apply_hand_edits(spec, document, products, originals, joint_limits=joint_limits)
