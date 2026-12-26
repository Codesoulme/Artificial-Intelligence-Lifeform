"""Scorer controls only. Fabricated scores are never included in model results."""
from copy import deepcopy
from itertools import product
import analyze as a
import audit as b


def vector(x):return [float(i==x) for i in range(4)]


def artificial(c,kind):
    # Generate inputs by coordinate, independently of the scorer's pair inversion.
    records=[]
    for i,j,y in product(range(4),repeat=3):
        s=[16+i,24+j,c];tests=[s,[16+(i+2)%4,24+j,c],[16+i,24+(j+2)%4,c]]
        zs=[vector(0)];queries=[]
        for q in tests[1:]:
            match=q[c-34]==s[c-34]
            take={'true':match,'inverse':not match,'copy':True,'ignore':False}[kind]
            zs.append(vector(y if take else (y+1)%4));queries.append([float(take),float(not take)]+[0.]*62)
        signature=dict(key=[1.]+[0.]*63,pre=queries,post=queries)
        records.append(dict(question=s,receipt=y,queries=tests,before=[vector(0)]*3,after=zs,vectors={'2':signature,'4':signature}))
    return records


def check():
    for stem in a.STEMS:
        seen=a.training(stem)
        for cue in (34,35):
            groups={}
            for k in ('true','inverse','copy','ignore'):
                r,u=[artificial(c,k) for c in (cue,69-cue)]
                rr=[a.pair(r,u,j,cue,y,seen) for j,y in product(range(16),range(4))]
                for held,n in ((True,48),(False,16)):
                    cases=[x for x in rr if x['held']==held];v=a.metrics(cases);b.equal(v,b.recount(cases))
                    assert v['n']==n and v['joint']==n*(k=='true') and v['wrong']==n*(k=='inverse')
                    assert v['contrast']=={'true':n,'inverse':-n,'copy':0,'ignore':0}[k]
                    if held:groups[k]=dict(held=v,old=dict(lost=0))
            group=dict(tied=groups['true'],native=groups['copy'],shuffle=groups['inverse'])
            assert all(a.gates(group).values())
            group['tied']['old']['lost']=10;assert a.gates(group)['retain']
            group['tied']['old']['lost']=11;assert not a.gates(group)['retain']
            for k in ('copy','inverse','ignore'):
                group['tied']=groups[k];assert not a.gates(group)['answers']
    # Alternating layer successes cannot satisfy the same-layer rule.
    sample={f'{s}-c{c}':dict(gates={'2':c==34,'4':c==35,'margin':True,'answers':True,'retain':True}) for s in a.STEMS for c in (34,35)}
    assert all(not d['passed'] for d in a.decisions(sample).values())
    for item in sample.values():item['gates']['4']=True
    assert all(d['passed'] for d in a.decisions(sample).values())
    print('Scorer controls passed: correct, reversed, copy, ignore, old-skill boundary, stable layer.')


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    check()
