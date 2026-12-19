"""Bind canonical contact regions to the one compiled H-hand/N-entity scene.

This is geometry identity, not a first-pose tracking policy or an inference of
physical contact. The frozen five-mode evaluation contract owns task semantics.
"""
import copy
import hashlib
import json

from scene_adapter.embodiment import RobotEmbodimentSpec


def build_contract(model, document, mapping, *, model_sha256):
    """Describe native contact geometry without compiling or modifying the scene."""
    import mujoco
    hands = document['hands']
    if not isinstance(hands,list) or not 1 <= len(hands) <= 2 or len(set(hands)) != len(hands) or not set(hands) <= {'left','right'}:
        raise ValueError('Contact binding requires an ordered list of one or two participating hands')
    if not isinstance(model_sha256,str) or len(model_sha256) != 64 or any(c not in '0123456789abcdef' for c in model_sha256):
        raise ValueError('Contact binding requires the final compiled MJB SHA-256')
    embodiment = RobotEmbodimentSpec.from_dict(document['robot_embodiment'])
    if not set(hands) <= set(embodiment.hands):
        raise ValueError('A participating hand is absent from the robot embodiment')
    surfaces = embodiment.resolve_surfaces(model)
    if {side for side,_ in surfaces} != set(hands):
        raise ValueError('Native robot hands differ from the declared participating hands')
    explicit_geoms = set(map(int,model.pair_geom1)) | set(map(int,model.pair_geom2))
    inventory = [dict(id=g,name=model.geom(g).name,body=model.body(int(model.geom_bodyid[g])).name,
                      body_id=int(model.geom_bodyid[g]),
                      collision_enabled=bool(model.geom_contype[g] or model.geom_conaffinity[g] or g in explicit_geoms))
                 for g in range(model.ngeom)]
    entities = {}
    owned_bodies = {}
    for entity, spec in mapping.items():
        root = mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,spec['body_name'])
        if root <= 0 or spec['kind'] not in ('robot','free','static'):
            raise ValueError('Contact domain must name a compiled robot/free/static body: '+entity)
        bodies = {root}
        for body in range(root+1,model.nbody):
            if int(model.body_parentid[body]) in bodies:
                bodies.add(body)
        if any(body in owned_bodies for body in bodies):
            raise ValueError('Declared contact entity domains overlap')
        owned_bodies.update({body:entity for body in bodies})
        geom_ids = [row['id'] for row in inventory if row['body_id'] in bodies and row['collision_enabled']]
        if not geom_ids:
            raise ValueError('Declared physical entity has no collision geometry: '+entity)
        entities[entity] = dict(body_name=spec['body_name'],kind=spec['kind'],role=spec['role'],geom_ids=geom_ids)
    hand_entities = {}
    regions = {}
    for side in hands:
        matches = [entity for entity,spec in entities.items()
                   if spec['kind']=='robot' and spec['body_name']==embodiment.hands[side]['root_body']]
        if len(matches)!=1:
            raise ValueError('Every participating hand must bind one robot entity')
        entity, = matches
        hand_entities[side] = entity
        for region in ('thumb','index','middle','ring','pinky','palm'):
            surface = surfaces[(side,region)]
            ids = list(map(int,surface['geom_ids']))
            if not set(ids) <= set(entities[entity]['geom_ids']):
                raise ValueError('Configured surface escapes its robot collision domain')
            regions[side+'_'+region] = dict(entity_id=entity,geom_ids=ids,
                geom_names=[inventory[g]['name'] for g in ids if inventory[g]['name']],
                primary_geom_ids=surface['primary_geom_ids'],
                pad_geom_ids=surface['pad_geom_ids'],
                link_geom_ids={segment:link['geom_ids'] for segment,link in surface['links'].items()},
                unnamed_geom_bindings=[inventory[g] for g in ids if not inventory[g]['name']])
    if {entity for entity,spec in entities.items() if spec['kind']=='robot'} != set(hand_entities.values()):
        raise ValueError('A compiled robot entity was omitted from participating hands')
    for entity,spec in entities.items():
        if spec['kind']=='robot':
            continue
        ids=spec['geom_ids']
        regions['entity:'+entity]=dict(entity_id=entity,geom_ids=ids,
            geom_names=[inventory[g]['name'] for g in ids if inventory[g]['name']],
            unnamed_geom_bindings=[inventory[g] for g in ids if not inventory[g]['name']])
    unowned = [row['id'] for row in inventory if row['collision_enabled'] and row['body_id'] not in owned_bodies]
    for geom in unowned:
        body=inventory[geom]['body_id']
        if model.body_weldid[body] != 0:
            raise ValueError('Dynamic collision geometry has no declared entity')
    contract = dict(schema='reference_bundle.evaluation_geometry.v1',model_sha256=model_sha256,
        hands=list(hands),hand_entities=hand_entities,entities=entities,
        robot_embodiment=copy.deepcopy(document['robot_embodiment']),
        contact_role_policy=dict(schema='reference_bundle.contact_regions.v1',model_sha256=model_sha256,
            geom_bindings=inventory,regions=regions,unowned_static_geom_ids=unowned,
            measurement_eligibility='Native masks, exclusions and explicit pairs determine actual contact eligibility'),
        physical_contact_evidence='not_observed',physical_success_claimed=False)
    encoded=json.dumps(contract,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    contract['contract_id']=hashlib.sha256(encoded).hexdigest()
    return contract
