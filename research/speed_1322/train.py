"""Sequential evidence over transition speeds from two noisy readings."""
from pathlib import Path
import time
import sys
from itertools import product
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from latent_1320.train import read,save,digest,SEEDS,stream,estimate,samples

MAIN='adaptive'
NAMES=(MAIN,'equal','static','switch')
SPEEDS=(0.,1/128,1/32,1/8)
CASES=['independent','copy','up','down','many_up','many_down']


def train():
    return dict(seed=761322,shape=[4,192,48],cases=CASES)


def material(fit):
    raw=np.random.default_rng(fit['seed']).random(fit['shape'])
    a,b,_,y=stream(raw,.08)
    for case in fit['cases']:
        begin=int(case in ('copy','down','many_down'))
        clock=np.arange(len(a))
        flips=clock//32 if case.startswith('many') else ((clock>=64) if case in ('up','down') else clock*0)
        modes=(begin+flips)%2
        yield case,a,np.where(modes[:,None],a,b),y,modes


def filter_all(a,b,params,hazard,actual=None):
    copies=[0.,.5,1.] if actual is None else [0.]
    grid=list(product(params['rates'],copies))
    entry,stay=params['enter'],params['stay']
    e=entry/(1-stay+entry)
    states=list(product(range(2),repeat=3))
    y,u,v=np.asarray(states).T
    jump=np.zeros((len(grid),8,8))
    for j,(p,c) in enumerate(grid):
        change=np.array([[1-p,p],[p,1-p]])
        noise=np.array([[1-entry,entry],[1-stay,stay]])
        jump[j]=np.kron(change,np.kron(noise,noise))
    copy=np.array([c for _,c in grid])[:,None,None]
    prior=.5*np.where(u,e,1-e)*np.where(v,e,1-e)
    dist=np.broadcast_to(prior,(len(grid),a.shape[1],8))/len(grid)
    out=[]
    evidence=[]
    for i,(left,right) in enumerate(zip(a,b)):
        if i:
            dist=dist@jump
            if hazard:
                x=dist.reshape(len(params['rates']),3,len(left),8)
                updated=(1-hazard)*x+hazard*x.mean(axis=1,keepdims=True)
                assert np.allclose(x.sum(1),updated.sum(1),rtol=0,atol=1e-13)
                dist=updated.reshape(dist.shape)
        if actual is not None:
            copy=float(actual[i])
        match=(left[:,None]==(y^u))
        other=(right[:,None]==(y^v))
        likelihood=match*(copy*(left==right)[:,None]+(1-copy)*other)
        dist=dist*likelihood
        scale=dist.sum(axis=(0,2),keepdims=True)
        evidence.append(scale.ravel())
        dist/=scale
        out.append(dist[:,:,4:].sum(axis=(0,2)))
    return np.asarray(out),np.asarray(evidence)


def decide(p):
    return np.where(p<=.25,0,np.where(p>=.75,1,-1))


def mixture(a,b,params):
    branches=[filter_all(a,b,params,hz) for hz in SPEEDS]
    prob=np.stack([p for p,f in branches],axis=2)
    density=np.stack([f for p,f in branches],axis=2)
    log_mass=np.log(density).cumsum(axis=0)
    weight=np.exp(log_mass-log_mass.max(axis=2,keepdims=True))
    weight/=weight.sum(axis=2,keepdims=True)
    return dict(adaptive=(prob*weight).sum(2),equal=prob.mean(2),
                static=prob[:,:,0],switch=prob[:,:,2]),weight[-1]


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
    print('Locked evaluation archives',len(result))
