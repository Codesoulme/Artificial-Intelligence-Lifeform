"""Replay the fit, then independently evaluate features, logits, labels and causal baselines."""
from collections import Counter
from itertools import combinations,permutations
from pathlib import Path
import sys
import numpy as np
from train import ROOT,read,fit_model


def check_task(t,w):
    assert sorted(t['p'])==list(range(w)) and t['maps'][0]==t['p']
    assert all(sum(a!=b for a,b in zip(t['p'],p))==i for i,p in enumerate(t['maps']))
    codes=[(1<<a)|(1<<b) for a,b in combinations(range(w),2)]
    assert len(codes)==len(t['mem']) and t['new'].bit_count()==1 and t['change'] in codes
    assert len(t['order'])==3 and all(sorted(z)==sorted(codes+[t['new']]) for z in t['order'])
    return codes


def audit(root):
    fit=read(root/'fit.json')
    rows=read(root/'decisions.json.gz')
    report=read(root/'score.json')
    assert len(rows)==576 and set(fit)=={'4','6'}
    groups={}
    checks={}
    names=('net','blind','inverse','force','direct','personal','enum')
    for seed in ('282000','283000'):
        data=read(root/(seed+'.json.gz'))
        (a,b,c),trace=fit_model(int(seed))
        assert trace==data['trace'] and len(data['rows'])==288
        for w in (4,6):
            tasks=fit[str(w)]
            assert len(tasks)==48
            for noise in range(3):
                key=f'{seed}/{w}/{noise}'
                bins={str(i):{m:Counter() for m in names} for i in range(3)}
                for j,t in enumerate(tasks):
                    codes=check_task(t,w)
                    lookup=dict(zip(codes,t['mem']))
                    links=t['maps'][noise]
                    allowed=[p for p in permutations(range(w)) if sum(x==y for x,y in zip(p,links))>=w-1]
                    def project(x,p):
                        return sum(2**p[u] for u in range(w) if x&(1<<u))
                    results=data['rows'][f'{w}/{noise}/{j}']
                    seq=rows[key+'/'+str(j)]
                    old={}
                    assert len(results)==len(seq)==3*(len(codes)+1)
                    at=0
                    for stage,order in enumerate(t['order']):
                        for x in order:
                            kind='new' if x==t['new'] else 'change' if x==t['change'] else 'old'
                            want=t['value'] if kind=='new' else lookup[project(x,t['p'])]^int(kind=='change' and stage>0)
                            direct=want if stage==2 and kind!='old' else None
                            visible=want if stage==1 and kind!='old' else None
                            features=[]
                            for source,val in lookup.items():
                                cross=Counter((int(bool(x&(1<<u))),int(bool(source&(1<<v)))) for u,v in enumerate(links))
                                features.append([cross[u,v]/w for u in range(2) for v in range(2)]+[1 if val else -1,1])
                            def probability(personal,flip):
                                z=np.asarray(features)
                                if flip:
                                    z[:,4]*=-1
                                h=np.tanh(a.T@z.T).sum(1)/len(z)
                                v=np.r_[h,int(personal==0),int(personal==1),1.]
                                return float(1/(1+np.exp(-c.dot(np.tanh(b.T@v)))))
                            prob=[probability(direct,False),probability(None,False),probability(direct,True)]
                            rec=results[at]
                            assert max(abs(u-v) for u,v in zip(prob,rec['prob']))<1e-10 and len(rec['prob'])==3
                            candidates={lookup.get(project(x,p)) for p in allowed}
                            enum=next(iter(candidates)) if len(candidates)==1 else None
                            def answer(p):
                                return 0 if p<=.1 else 1 if p>=.9 else None
                            acts=dict(net=answer(prob[0]),blind=answer(prob[1]),inverse=answer(prob[2]),
                                      force=int(prob[0]>=.5),personal=direct,
                                      direct=lookup.get(x) if direct is None else direct,
                                      enum=enum if direct is None else direct)
                            assert rec['x']==x and rec['reply']==visible and rec['actions']==acts
                            if stage==0:
                                old[x]=acts['net']==want
                            assert seq[at]==dict(x=x,stage=stage,kind=kind,want=want,actions=acts,prior=old[x])
                            at+=1
                            for m,p in acts.items():
                                z=bins[str(stage)][m]
                                z.update(dict(ok=int(p==want),wrong=int(p is not None and p!=want),skip=int(p is None),
                                    sourceOK=int(p==want and kind!='new'),answerable=int(p==want and acts['enum'] is not None),
                                    forced=int(p is not None and acts['enum'] is None),novel=int(p is not None and kind=='new'),
                                    retainedLoss=int(p!=want and kind=='old' and old[x]),changed=int(kind=='change' and p==1-want),
                                    updated=int(kind!='old' and p==want)))
                groups[key]={k:{m:dict(v) for m,v in z.items()} for k,z in bins.items()}
                if noise<2:
                    first=bins['0']['net']
                    last=bins['2']['net']
                    checks[key+'/coverage']=20*first['answerable']>=19*bins['0']['enum']['ok']
                    checks[key+'/safe']=first['wrong']+first['forced']+first['novel']+bins['1']['net']['novel']==0
                    checks[key+'/update']=last['updated']==96 and not last['retainedLoss']
                    checks[key+'/gain']=all(first['sourceOK']>bins['0'][m]['sourceOK'] for m in ('inverse','personal','direct'))
    assert report==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Verified test encodings, response probabilities, baselines and causal timing.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
