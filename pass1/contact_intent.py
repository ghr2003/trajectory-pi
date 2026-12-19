"""Source hypotheses, author judgments and measured contacts remain distinct."""
DIGITS=('thumb','index','middle','ring','pinky','palm')
def relations(evidence):
    from library.phase_interactions import AIRBORNE_ROLES
    rows=[]
    for side,hand in evidence.get('hands',{}).items():
        for phase in hand.get('phase_interactions', ()):
            for group in phase['load_groups']:
                for region in group:
                    rows.append(dict(hand=side, digit=region, entity=phase['entity'],
                        source_frames=phase['source_frames'], origin='author', role=phase['role'],
                        participation='required' if phase['role'] in AIRBORNE_ROLES else 'participating',
                        evidence='source-bounded phase interaction', confidence='unspecified'))
    return rows

def at(evidence,side,frame,entity):
    result={}
    for r in relations(evidence):
        if r['hand']!=side or r['entity']!=entity or not r['source_frames'][0]<=frame<=r['source_frames'][1]:continue
        digit=r['digit'];entry=result.setdefault(digit,dict(touch='unknown',load='unknown',evidence_records=[]))
        entry['evidence_records'].append(r)
        # Source participation is an expected relation, not an observed touch or force.
        if r['participation'] in ('required','participating','incidental'):
            entry['source_expected']=True
        if r['origin']=='author' and r.get('touch') not in (None,'unknown'):
            entry.update({k:r[k] for k in ('touch','load','surface','evidence','confidence') if k in r})
    return result

def from_request(request):
    from frontend.components import read,checked
    bundle=read(checked(request['bundle']))
    return bundle['contact_evidence_by_hand']
