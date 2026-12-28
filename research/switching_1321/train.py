"""Inference with changing dependence from two noisy readings."""
from pathlib import Path
import time
import sys
from itertools import product
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from latent_1320.train import read,save,digest,SEEDS,stream,estimate,samples

MAIN='switch'
HAZARD={MAIN:1/32,'static':0.,'fresh':1.}
NAMES=tuple(HAZARD)
CASES={'up':(0,1),'down':(1,0),'independent':(0,0),'copy':(1,1)}


def train():
    raw=np.random.default_rng(761321).random((4,160,96))
    a,b,_,y=stream(raw,.08)
    fit={}
    for m,(first,last) in CASES.items():
        c=np.where(np.arange(len(a))[:,None]<64,first,last)
        fit[m]=dict(a=a.tolist(),b=np.where(c,a,b).tolist(),truth=y.tolist())
    return fit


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
    trust=[]
    for i,(left,right) in enumerate(zip(a,b)):
        if i:
            dist=dist@jump
            if hazard:
                x=dist.reshape(len(params['rates']),3,len(left),8)
                updated=(1-hazard)*x+hazard*x.mean(axis=1,keepdims=True)
                assert np.allclose(x.sum(1),updated.sum(1),rtol=0,atol=1e-13)
                dist=updated.reshape(dist.shape)
        if actual is not None:
            copy=float(actual[int(i>=64)])
        match=(left[:,None]==(y^u))
        other=(right[:,None]==(y^v))
        likelihood=match*(copy*(left==right)[:,None]+(1-copy)*other)
        dist=dist*likelihood
        dist/=dist.sum(axis=(0,2),keepdims=True)
        out.append(dist[:,:,4:].sum(axis=(0,2)))
        if actual is None:
            mass=dist.reshape(len(params['rates']),3,len(left),8).sum(axis=(0,3))
            trust.append(mass[[0,2]].T)
    return np.asarray(out),np.asarray(trust)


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
