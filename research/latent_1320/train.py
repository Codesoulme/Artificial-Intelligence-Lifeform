"""Moment estimation and online inference from two noisy readings."""
from pathlib import Path
import time
import sys
from itertools import product
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from adaptive_1319.train import read,save,digest,SEEDS,features,stream,fit_model

MAIN='learned'
NAMES=(MAIN,'ends','known','mixed')
CASES={'slow':(.02,0.),'base':(.08,0.),'fast':(.24,0.),'partial':(.08,.6),'copy':(.08,1.)}
RATES=[.01,.05,.12,.30]


def train():
    raw=np.random.default_rng(761320).random((5,128,96))
    fit={}
    for m,(r,c) in CASES.items():
        a,b,_,y=stream(raw[:4],r)
        fit[m]=dict(a=a.tolist(),b=np.where(raw[4]<c,a,b).tolist(),truth=y.tolist())
    return fit


def samples(seed):
    rng=np.random.default_rng(seed)
    return [stream(rng.random((4,32,4096)),r)[:2] for r in RATES]


def estimate(groups):
    moments=[]
    for a,b in groups:
        x,y=2*a-1,2*b-1
        d=x*y
        moments.append([d.mean(),(d[1:]*d[:-1]).mean(),((x[1:]*x[:-1]+y[1:]*y[:-1])/2).mean()])
    u,v,_=np.mean(moments,axis=0)
    e=(1-np.sqrt(u))/2
    k=np.sqrt(v)
    q=(1-k)/4
    rates=[float((1-r/k)/2) for _,_,r in moments]
    enter=float(q/(1-e))
    stay=float(1-q/e)
    assert all(0<x<1 for x in [enter,stay,*rates])
    return dict(enter=enter,stay=stay,rates=rates)


def filter_all(a,b,params,copies):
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
    for i,(left,right) in enumerate(zip(a,b)):
        if i:
            dist=dist@jump
        match=(left[:,None]==(y^u))
        other=(right[:,None]==(y^v))
        likelihood=match*(copy*(left==right)[:,None]+(1-copy)*other)
        dist=dist*likelihood
        dist/=dist.sum(axis=(0,2),keepdims=True)
        out.append(dist[:,:,4:].sum(axis=(0,2)))
    return np.asarray(out)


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
