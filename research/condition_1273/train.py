"""Learn column predicates from demonstration answers, without per-input targets."""
from pathlib import Path
from itertools import product
from collections import Counter
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from reader_1269.train import examples,labels,read,digest,archive,save

MAIN=('1','2')
TASKS=('native','cross')
CUES=(34,35)
RULES=tuple(''.join(p) for p in product('*01',repeat=3))


def parameters(n):
    w=archive('reader_1269','fit.json')['models']['joint'+n]['weights']
    head=archive('split_1271','fit.json')['hard'+n]['full']['coef']
    return np.logaddexp(w[16:18],0.).tolist(),w[19:21],head


def encode(q,pool,weights):
    a,b=weights
    res=[]
    for index,x,(u,v) in pool:
        bits=''.join('1' if s==t else '0' for s,t in zip(q,x,strict=True))
        z=[a*j+b*k for j,k in zip(u,v,strict=True)]
        res.append((index,bits,z.index(max(z))))
    return res


def allowed(rule,code):
    return all(a=='*' or a==b for a,b in zip(rule,code,strict=True))


MEMBERS={r:{f'{c:03b}' for c in range(8) if allowed(r,f'{c:03b}')} for r in RULES}


def answer(values,params):
    _,(p,q),(a,b,c)=params
    bins=[values.count(k) for k in range(4)]
    if a+b*len(values)+c*sum(v*v for v in bins)<=0:
        return None
    z=[p*v+q*v*v for v in bins]
    return z.index(max(z))


def fit(samples,params):
    support=Counter(code for bag,_ in samples for _,code,_ in bag)
    errors={r:sum(answer([v for _,code,v in bag if code in MEMBERS[r]],params)!=y
                  for bag,y in samples) for r in RULES}
    best=min(errors.values())
    ties=[r for r in RULES if errors[r]==best]
    sizes=[r.count('*') for r in ties]
    return dict(n=len(samples),support=dict(support),errors=errors,best=best,
                short=[r for r in ties if r.count('*')==max(sizes)],
                long=[r for r in ties if r.count('*')==min(sizes)])


def train():
    raw=list(examples(True))
    keys=[k for k,_,_ in raw]
    assert len(keys)==len(set(keys))==1152
    y={k:None if v==0 else int(v-1) for k,v in zip(keys,labels(True,keys),strict=True)}
    models={}
    for n in MAIN:
        params=parameters(n)
        batches={(task,cue):[] for task in TASKS for cue in CUES}
        for key,q,pool in raw:
            prefix,j=key.rsplit('-',1)
            other=prefix+'-'+str(int(j)^1)
            bag=encode(q,[(i,x,v) for i,(x,v) in enumerate(pool)],params[0])
            batches['native',q[2]].append((bag,y[key]))
            batches['cross',q[2]].append((bag,y[other]))
        models[n]={task:{str(cue):fit(batches[task,cue],params) for cue in CUES} for task in TASKS}
    return models


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    before=time.perf_counter_ns()
    result=train()
    duration=time.perf_counter_ns()-before
    if len(sys.argv)==1:
        assert result==read(ROOT/'results/fit.json')
    else:
        save(Path(sys.argv[1]),'fit.json',result)
        save(Path(sys.argv[1]),'fit-time.json',dict(ns=duration))
    print('Fitted',[(n,t,k,r['best'],r['short']) for n,s in result.items() for t,z in s.items() for k,r in z.items()])
