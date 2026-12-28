"""Fit match probabilities on four-bit, noisy source assignments."""
from pathlib import Path
import random
import sys
import time
import numpy as np
from collections import Counter
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from evidence_1303.train import SEEDS,read,save,digest,objects,source

MAIN='degree'
MODELS=('local','size',MAIN)
METHODS=MODELS+('table',)


def train():
    tasks=source('pooling_1301')
    rng=random.Random(61304)
    base=objects(12)
    fresh=[]
    for _ in range(16):
        p=rng.sample(range(12),12)
        maps=[p.copy()]
        for i in rng.sample(range(12),2):
            z=maps[-1].copy()
            z[i]=(z[i]+rng.randrange(1,12))%12
            maps.append(z)
        queries=base+[1<<rng.randrange(12)]
        fresh.append(dict(p=p,maps=maps,mem=[rng.randrange(2) for x in base],
                          order=[rng.sample(queries,len(queries))]))
    tasks['12']=fresh
    for w,seq in tasks.items():
        for t in seq:
            m=t['mem']
            h=len(m)//4
            order=rng.sample(range(len(m)),len(m))
            t['mixed']=m.copy()
            for j in order[:h]:
                t['mixed'][j]=-1
            for j in order[h:2*h]:
                t['mixed'][j]=-2
    return tasks


def matrix(x,p,s):
    w=len(p)
    degrees=np.bincount(p,minlength=w)
    left=(np.asarray(x)[:,None]>>np.arange(w))&1
    right=(np.asarray(s)[:,None]>>np.arange(w))&1
    paired=right[:,p]
    unit=(degrees[p]==1).astype(int)
    extra=1-unit
    ones=np.ones((len(x),len(s)),int)
    local=[(left==a).astype(int)@(paired==b).astype(int).T for a in range(2) for b in range(2)]
    mis=(left*unit)@(1-paired).T+((1-left)*unit)@paired.T
    degree=[mis,((1-left)@extra)[:,None]*ones,(left@extra)[:,None]*ones,
            ones*(right@(degrees>1)),ones*(right@(degrees==0)),ones*(degrees==0).sum()]
    return dict(local=np.stack(local,2),size=np.stack(local+[ones*right.sum(1)],2),degree=np.stack(degree,2))


def history():
    hist={m:Counter() for m in MODELS}
    for i in range(4):
        for j in range(4):
            if i==j and i:
                continue
            p=list(range(4))
            p[i]=j
            for name,x in matrix(range(16),p,range(16)).items():
                for u,row in enumerate(x):
                    for v,z in enumerate(row):
                        hist[name][tuple(map(int,z)),int(u==v)]+=1
    return hist


def fit_model(seed):
    models={}
    trace={}
    for name,h in history().items():
        keys=sorted({k for k,y in h})
        n=np.array([h[k,0]+h[k,1] for k in keys])
        assert n.sum()==3328
        y=np.array([h[k,1] for k in keys])/n
        x=np.column_stack([keys,np.ones(len(keys))])
        rng=np.random.default_rng(seed)
        weights=[rng.normal(0,.2,(x.shape[1],24)),rng.normal(0,.2,25)]
        avg=[np.zeros_like(v) for v in weights]
        sq=[np.zeros_like(v) for v in weights]
        losses=[]
        for i in range(1,1601):
            a,b=weights
            hidden=np.tanh(x@a)
            z=hidden@b[:-1]+b[-1]
            prob=1/(1+np.exp(-z))
            err=n*(prob-y)/n.sum()
            grads=[x.T@((1-hidden*hidden)*b[:-1]*err[:,None]),np.r_[hidden.T@err,err.sum()]]
            for j,grad in enumerate(grads):
                avg[j]=.9*avg[j]+.1*grad
                sq[j]=.999*sq[j]+.001*grad**2
                weights[j]-=.015*(avg[j]/(1-.9**i))/(np.sqrt(sq[j]/(1-.999**i))+1e-8)
            if i in (1,200,1600):
                losses.append(float(n@(np.logaddexp(0,z)-z*y)/n.sum()))
        models[name]=weights
        trace[name]=dict(loss=losses,classes=len(keys),mixed=int(((y>0)&(y<1)).sum()))
        if name==MAIN:
            models['table']=dict(zip(keys,y.tolist()))
    return models,trace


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
    print('Locked write decisions',len(result))
