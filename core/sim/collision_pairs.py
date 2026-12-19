"""Static rigid-geom pair eligibility for the installed MuJoCo 3.3.7 engine.

This mirrors built-in model filters, not spatial broadphase or a contact test.
Explicit user clearance requirements are independent of native contact policy.
No model is loaded or simulation advanced by this module.

Authority: mujoco/3.3.7/src/engine/engine_collision_driver.c:
filterBodyPair, mj_collision and mj_collideGeoms; mjmodel.h disable bits.
"""
VERSION='mujoco337-rigid-pair-filter-v1'
FILTER_PARENT=1<<10
DISABLE_CONTACT=(1<<0)|(1<<4)


def from_model(model,owners):
    """Snapshot already-loaded immutable model metadata; no simulator calls."""
    fields=('geom_bodyid','geom_contype','geom_conaffinity','geom_type','body_parentid','body_weldid','exclude_signature','pair_geom1','pair_geom2')
    value={key:[int(x) for x in getattr(model,key)] for key in fields}
    value.update(geom_names=[model.geom(i).name or None for i in range(model.ngeom)],
        body_names=[model.body(i).name or None for i in range(model.nbody)],
        owners={int(k):v for k,v in owners.items()},disableflags=int(model.opt.disableflags),version=VERSION)
    return value


class PairFilter:
    def __init__(self,metadata):
        self.m=metadata;self.ngeom=len(metadata['geom_bodyid'])
        self.explicit={tuple(sorted((int(a),int(b)))) for a,b in zip(metadata['pair_geom1'],metadata['pair_geom2'])}
        self.excluded=set(metadata['exclude_signature']);self.names={n:i for i,n in enumerate(metadata['geom_names']) if n}
        self.owners={int(k):v for k,v in metadata['owners'].items()}
    def geom_id(self,value):
        if isinstance(value,str):value=self.names[value] if value in self.names else int(value) if value.isdigit() else -1
        if type(value) is not int or not 0<=value<self.ngeom:raise ValueError('unknown_collision_geom:'+str(value))
        return value
    def reference(self,gid):return self.m['geom_names'][gid] or str(gid)
    def hand_pair(self,a,b):return any(self.owners.get(self.m['geom_bodyid'][g]) in ('left','right') for g in (a,b))
    def reason(self,a,b):
        m=self.m
        if a==b:return 'same_geom'
        if m['disableflags']&DISABLE_CONTACT:return 'contact_disabled'
        # MuJoCo has no collider for plane-plane, plane-heightfield or two heightfields.
        if tuple(sorted((m['geom_type'][a],m['geom_type'][b]))) in ((0,0),(0,1),(1,1)):return 'no_collision_function'
        # Explicit native pairs bypass body, exclude and geom bitmask filters.
        if tuple(sorted((a,b))) in self.explicit:return 'native_explicit'
        ba,bb=m['geom_bodyid'][a],m['geom_bodyid'][b];wa,wb=m['body_weldid'][ba],m['body_weldid'][bb]
        if wa==wb:return 'same_weld_body'
        pa=m['body_weldid'][m['body_parentid'][wa]];pb=m['body_weldid'][m['body_parentid'][wb]]
        if not m['disableflags']&FILTER_PARENT and wa!=0 and wb!=0 and (wa==pb or wb==pa):return 'weld_parent'
        low,high=sorted((ba,bb))
        if (low<<16)+high in self.excluded:return 'body_exclude'
        if not (m['geom_contype'][a]&m['geom_conaffinity'][b] or m['geom_contype'][b]&m['geom_conaffinity'][a]):return 'bitmask'
        return 'native_dynamic'
    def eligible(self,a,b):return self.reason(a,b) in ('native_dynamic','native_explicit')


def whole_hand_constraints(metadata,explicit_avoid,allowed_penetration,*,support_geoms=(),finger_bodies=()):
    """Native-enabled hand pairs plus separately retained explicit user rules."""
    return _constraints(metadata, frozenset(('left','right')), explicit_avoid, allowed_penetration, 'whole_hand',frozenset(support_geoms),frozenset(finger_bodies))


def servo_owner_pair(first,second):
    """Canonical identity for a robot hand and a free or articulated target."""
    for hand,entity in ((first,second),(second,first)):
        if hand in ('left','right') and isinstance(entity,str) and entity.startswith('object:'):
            return hand,entity.removeprefix('object:')
    return None


def dynamic_scene_constraints(metadata,dynamic_owners,explicit_avoid,allowed_penetration):
    """Native-enabled pairs with a participating dynamic rigid body."""
    return _constraints(metadata, frozenset(dynamic_owners), explicit_avoid, allowed_penetration, 'dynamic_scene')


def _constraints(metadata,dynamic_owners,explicit_avoid,allowed_penetration,prefix,support_geoms=frozenset(),finger_bodies=frozenset()):
    filt=PairFilter(metadata);m=metadata;rows=[];seen_ids=set();rejected={};native_count=0
    participating={g for pair in filt.explicit for g in pair}
    collision=[g for g in range(filt.ngeom) if m['geom_contype'][g] or m['geom_conaffinity'][g] or g in participating]
    dynamic={g for g in collision if filt.owners.get(m['geom_bodyid'][g]) in dynamic_owners}
    for ai,a in enumerate(collision):
        for b in collision[ai+1:]:
            if a not in dynamic and b not in dynamic:continue
            reason=filt.reason(a,b)
            if reason not in ('native_dynamic','native_explicit'):
                rejected[reason]=rejected.get(reason,0)+1;continue
            pair_id=f'{prefix}_{a}_{b}';seen_ids.add(pair_id);native_count+=1
            rows.append(dict(pair_id=pair_id,geom_a=filt.reference(a),geom_b=filt.reference(b),clearance_m=0.,allowed_penetration_m=allowed_penetration,
                constraint_source=reason,native_collision_eligible=True,native_filter_reason=None))
            if prefix=='whole_hand':
                grasp=servo_owner_pair(filt.owners.get(m['geom_bodyid'][a]),filt.owners.get(m['geom_bodyid'][b]))
                if grasp is not None:rows[-1]['servo_owner_pair']=grasp
                for hand_geom,support_geom in ((a,b),(b,a)):
                    hand_body=m['geom_bodyid'][hand_geom]
                    support_body=m['geom_bodyid'][support_geom]
                    hand=filt.owners.get(hand_body)
                    if (hand in dynamic_owners and support_geom in support_geoms
                            and m['body_weldid'][support_body]==0):
                        rows[-1].update(support_hand=hand,support_geom=support_geom,
                                        support_hand_part='finger' if hand_body in finger_bodies else 'palm',
                                        allowed_penetration_m=0.)
    explicit_records=[]
    for requested in explicit_avoid:
        a,b=filt.geom_id(requested['geom_a']),filt.geom_id(requested['geom_b']);reason=filt.reason(a,b);pair_id=requested['pair_id']
        if pair_id in seen_ids:raise ValueError('duplicate_or_reserved_collision_pair_id:'+pair_id)
        seen_ids.add(pair_id);eligible=reason in ('native_dynamic','native_explicit')
        row=dict(requested,geom_a=filt.reference(a),geom_b=filt.reference(b),constraint_source='explicit_user_avoid',native_collision_eligible=eligible,native_filter_reason=None if eligible else reason)
        rows.append(row);explicit_records.append(dict(pair_id=pair_id,geom_ids=[a,b],native_collision_eligible=eligible,native_filter_reason=None if eligible else reason))
    audit=dict(version=VERSION,native_pair_count=native_count,explicit_avoid_pair_count=len(explicit_avoid),constraint_count=len(rows),
        rejected_native_candidates=rejected,explicit_user_constraints=explicit_records,
        scope='native built-in rigid collision eligibility; spatial broadphase and actual native contacts remain unchanged')
    return rows,audit
