"""Independent paired generation and single-history scalar recurrence checks."""
from pathlib import Path
import math
import sys
import numpy as np
from train import ROOT,read,fit_model,fingerprint


def datasets():
    rng=np.random.default_rng(761338)
    for i in range(256):
        high=[1 if x<10 else -1 for x in rng.permutation(12)]
        low=[-x for x in high]
        tails={n:[1 if 2*j<n else -1 for j in rng.permutation(n)] for n in (0,2,4,8,16,32)}
        for case,left,right in [('single',high,low),('order',low+high,high+low)]:
            if case=='order':
                assert sum(left)==sum(right)==0
            yield f'{case}/{i}',[left,right],tails


def runnet(params,x,start=None):
    w,u,b,v,d=params
    state=np.zeros(8) if start is None else start.copy()
    for val in x:
        state=np.tanh(w.T@state+(u if val==1 else -u)+b)
    return 1/(1+math.exp(-float(v@state+d[0]))),state


def filter_score(x):
    high=low=.5
    for v in x:
        high*=.8 if v==1 else .2
        low*=.2 if v==1 else .8
        high,low=.98*high+.02*low,.98*low+.02*high
    return (.95*high+.20*low)/(high+low)


def fixed(x):
    return .20+.75/(1+4.**(-sum(x)))


def audit(root):
    assert read(root/'fit.json')==dict(seed=761338,count=256)
    rows=read(root/'decisions.json.gz')
    assert len(rows)==6144
    groups={}
    checks={}
    extra={}
    for seed in ('282000','283000'):
        models,trace=fit_model(int(seed))
        raw=read(root/(seed+'.json.gz'))
        assert trace==raw['trace'] and len(raw['records'])==512
        for key,prefix,tails in datasets():
            records=raw['records'][key]
            states={}
            for m,params in models.items():
                z=records[m]
                assert fingerprint(z['body'])==z['checksum']
                assert z['body']['prefix']==list(map(list,zip(*prefix)))
                states[m]=[runnet(params,x)[1] for x in prefix]
                assert np.max(abs(np.array(states[m])-np.array(z['body']['state'])))<1e-11
            for n,tail in tails.items():
                assert sum(tail)==0
                scores={m:[runnet(params,tail,h)[0] for h in states[m]] for m,params in models.items()}
                scores['reset']=[runnet(models['switch'],tail)[0]]*2
                x=[p+tail for p in prefix]
                scores.update(two=[fixed(v[-2:]) for v in x],four=[fixed(v[-4:]) for v in x],
                    counts=[fixed(v) for v in x],filter=[filter_score(v) for v in x])
                rec=rows[f'{seed}/{key}/{n}']
                assert set(rec)==set(scores)
                label=seed+'/'+key.split('/')[0]+'/'+str(n)
                group=groups.setdefault(label,{})
                for m,pair in scores.items():
                    if m in models:
                        assert records[m]['results'][str(n)]==rec[m]
                    acts=[int(p>=.75) for p in pair]
                    assert acts==rec[m]['acts']
                    vals=rec[m]['scores']
                    assert all(abs(p-v*1e-7)<5.001e-8 for p,v in zip(pair,vals))
                    names=('neither','reverse','right','both')
                    z=group.setdefault(m,dict(n=0,right=0,reverse=0,both=0,neither=0,delta=0,cost10=0))
                    z['n']+=1
                    z[names[2*acts[0]+acts[1]]]+=1
                    z['cost10']+=(2 if acts[0] else 10)+(32 if acts[1] else 10)
                    z['delta']+=vals[0]-vals[1]
        for case in ('single','order'):
            for length in (0,4,8,16,32):
                k=f'{seed}/{case}/{length}'
                g=groups[k]
                z=g['switch']
                if not length:
                    checks[k+'/initial']=z['right']/256>=.90
                else:
                    dest=extra if length>8 else checks
                    dest[k+'/pair']=z['right']/256>=.7
                    dest[k+'/reverse']=z['reverse']/256<=.05
                    if length<=8:
                        checks[k+'/cost']=z['cost10']<5120 and all(z['cost10']<g[m]['cost10'] for m in ('reset','two','four'))
    assert read(root/'score.json')==dict(groups=groups,checks=checks,long_checks=extra,
                                       keep=all(checks.values()),extended=all(extra.values()))
    print('Independently checked paired histories, prefix states and finite windows.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
