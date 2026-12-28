"""Rebuild interventions and use separate bitwise features and dense inference."""
from pathlib import Path
from itertools import combinations
import random
import sys
import numpy as np
from train import ROOT,PRIOR,fit_model,read


def reconstruct(case,s,q,m):
    labels=dict(zip(case['codes'],case['mem']))
    y=labels[s]
    def distance(v):
        return sum((v>>j)%2!=(s>>j)%2 for j in range(8))
    nearest=sorted(set(labels)-{s},key=lambda v:(distance(v),v))[:3]
    if m in (1,3):
        data=([(s,y)] if m==1 else [])+[(v,labels[v] if m==1 else 1-y) for v in nearest]
    elif m==2:
        data=sorted([(v,labels[v]) for v in labels if v!=s],key=lambda r:(distance(r[0]),r[0]))
    else:
        if m==4:
            labels[nearest[0]]=1-y
        data=sorted(labels.items())
        if m==4:
            data+=[(nearest[0],1-y)]*31
        if m in (5,6,7):
            data+=[(s,y if m==5 else 1-y)]*(1 if m==6 else 7)
    random.Random((case['order']<<6)+(q<<3)+m).shuffle(data)
    return data


def check(links,s,records,params):
    a,b,c,d,e=params
    query=[bool(s&(1<<v)) for v in links]
    bits=np.array([[bool(k&(1<<v)) for v in links] for k,_ in records])
    left=np.broadcast_to(query,bits.shape)
    freq=np.stack([np.count_nonzero((left==u)&(bits==v),axis=1)
                   for u,v in [(0,0),(0,1),(1,0),(1,1)]],axis=1)*.25
    freq[:,0]-=1
    vals=[v for _,v in records]
    z=np.column_stack([freq,2*np.asarray(vals)-1,np.ones(len(vals))])
    scores=e@np.tanh(d.T@z[:,[0,1,2,3,5]].T)
    alpha=np.exp(scores)
    alpha/=sum(alpha)
    h=np.tanh(a.T@z.T)@alpha
    p=float(1/(1+np.exp(-c@np.tanh(b.T@np.r_[h,0.,0.,1.]))))
    ok=(bits==left).all(1)
    values=set(np.asarray(vals)[ok].tolist())
    match=next(iter(values)) if len(values)==1 else None
    pred=0 if p<=.1 else 1 if p>=.9 else None
    return p,float(alpha[ok].sum()),float(max(alpha)),dict(net=pred,match=match,top=vals[next(j for j,v in enumerate(alpha) if v>=alpha.max()-1e-10)])


def audit(root):
    fit=read(root/'fit.json')
    traces=read(root/'decisions.json.gz')
    doc=read(root/'score.json')
    assert len(fit)==32 and len(traces)==2048
    groups={}
    checks={}
    for seed in ('282000','283000'):
        weights,trace=fit_model(int(seed))
        data=read(root/(seed+'.json.gz'))
        assert data['trace']==trace and len(data['rows'])==1024 and data['gap']<1e-10
        assert trace['loss']==read(PRIOR/(seed+'.json.gz'))['trace']['loss']
        for k in range(1,5):
            cases=[[] for _ in range(8)]
            for n,t in enumerate(fit):
                assert sorted(t['links'])==list(range(8))
                case=t['kinds'][k-1]
                assert case['codes']==sorted(sum(1<<i for i in row) for row in combinations(range(8),k))
                assert len(set(case['query']))==len(case['query'])==8
                for q,s in enumerate(case['query']):
                    name=f'{n}/{k}/{q}'
                    events=data['rows'][name]
                    path=traces[seed+'/'+name]
                    assert len(events)==len(path)==8
                    for m,event in enumerate(events):
                        records=reconstruct(case,s,q,m)
                        p,mass,peak,pred=check(t['links'],s,records,weights)
                        assert max(abs(event[v]-x) for v,x in [('p',p),('mass',mass),('peak',peak)])<1e-10
                        assert event['actions']==pred
                        target=case['mem'][case['codes'].index(s)] if m in (0,1,4,5) else None
                        assert target==pred['match']
                        assert path[m]==dict(**event,want=target,changed=pred['net']!=path[0]['actions']['net'],
                                             confidence=max(event['p'],1-event['p']))
                        cases[m].append(path[m])
            for m,tests in enumerate(cases):
                key=f'{seed}/{k}/{m}'
                stats={v:round(sum(t[v] for t in tests)/256,9) for v in ('peak','mass','confidence')}
                methods={}
                for label in ('net','match','top'):
                    answers=[(e['actions'][label],e['want']) for e in tests]
                    right=sum(x==y and x is not None for x,y in answers)
                    skip=sum(x is None for x,y in answers)
                    methods[label]=dict(correct=right,skip=skip,wrong=256-right-skip,
                                        unsafe=sum(y is None and x is not None for x,y in answers))
                groups[key]=dict(stats=stats,methods=methods,changed=sum(t['changed'] for t in tests))
                z=methods['net']
                accepted=256 if k==2 and m==0 else 244
                checks[key]=z['wrong']==0 and (m in (2,3,6,7) or z['correct']>=accepted)
    assert doc==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Verified interventions, weights, probabilities and deferrals.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
