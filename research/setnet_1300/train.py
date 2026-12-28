"""Deterministic tasks. Labels are never supplied to the learner before its decision."""
from pathlib import Path
from itertools import combinations,permutations
import sys
import time
import random
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from online_1299.train import SEEDS,read,save,digest

MAIN='net'
METHODS=(MAIN,'enum','direct','personal','force','blind','inverse')


def objects(w):
    return [2**i+2**j for i,j in combinations(range(w),2)]


def map_to(x,p):
    return sum(1<<k for i,k in enumerate(p) if x>>i&1)


def task(rng,w):
    base=objects(w)
    mem=[rng.randrange(2) for _ in base]
    p=rng.sample(range(w),w)
    bad=rng.sample(range(w),2)
    maps=[p.copy()]
    for a in bad:
        z=maps[-1].copy()
        z[a]=(p[a]+rng.randrange(1,w))%w
        maps.append(z)
    new=1<<rng.randrange(w)
    return dict(mem=mem,p=p,maps=maps,new=new,value=rng.randrange(2),change=rng.choice(base))


def train():
    rng=random.Random(51300)
    out={}
    for w in (4,6):
        tasks=[]
        for _ in range(48):
            t=task(rng,w)
            codes=objects(w)+[t['new']]
            t['order']=[rng.sample(codes,len(codes)) for i in range(3)]
            tasks.append(t)
        out[str(w)]=tasks
    return out


def truth(t,x,stage):
    if x==t['new']:
        return t['value']
    k=objects(len(t['p'])).index(map_to(x,t['p']))
    return t['mem'][k]^int(stage>0 and x==t['change'])


def features(x,links,mem):
    w=len(links)
    out=[]
    for a,y in zip(objects(w),mem):
        freq=[0]*4
        for i,j in enumerate(links):
            freq[2*(x>>i&1)+(a>>j&1)]+=1
        out.append([v/w for v in freq]+[2*y-1,1.])
    return out


def episodes():
    rng=random.Random(41300)
    xs,ps,ys=[],[],[]
    for _ in range(8192):
        t=task(rng,4)
        x=rng.choice(objects(4)+[t['new']])
        xs.append(features(x,t['maps'][rng.randrange(2)],t['mem']))
        direct=rng.randrange(2) if rng.random()<.25 else None
        ps.append([int(direct==0),int(direct==1),1])
        ys.append(truth(t,x,0) if direct is None else direct)
    return tuple(np.asarray(z,dtype=float) for z in (xs,ps,ys))


def forward(x,p,weights):
    a,b,c=weights
    h=np.tanh(x@a)
    u=np.concatenate([h.mean(1),p],axis=1)
    z=np.tanh(u@b)
    prob=1/(1+np.exp(-(z@c)))
    return prob,(h,u,z)


def fit_model(seed):
    x,p,y=episodes()
    rng=np.random.default_rng(seed)
    weights=[rng.normal(0,.25,size=s) for s in [(6,24),(27,24),(24,)]]
    avg=[np.zeros_like(w) for w in weights]
    sq=[np.zeros_like(w) for w in weights]
    trace=[]
    for i in range(1,1401):
        k=rng.integers(0,len(y),128)
        v=x[k]
        prob,(h,u,z)=forward(v,p[k],weights)
        diff=(prob-y[k])/len(k)
        dz=diff[:,None]*weights[2]*(1-z*z)
        dh=(dz@weights[1].T)[:,:24,None].transpose(0,2,1)*(1-h*h)/v.shape[1]
        grads=[v.reshape(-1,6).T@dh.reshape(-1,24),u.T@dz,z.T@diff]
        for j,grad in enumerate(grads):
            avg[j]=.9*avg[j]+.1*grad
            sq[j]=.999*sq[j]+.001*grad**2
            weights[j]-=.006*(avg[j]/(1-.9**i))/(np.sqrt(sq[j]/(1-.999**i))+1e-8)
        if i in (1,100,500,1400):
            loss=-np.mean(np.log(np.where(y[k],prob,1-prob)))
            trace.append([i,float(loss)])
    assert np.isfinite(trace).all()
    return weights,trace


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
