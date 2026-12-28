"""Treat another imperfect observation as a training target for current memory."""
from itertools import product
from pathlib import Path
import time
import sys
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from delayed_1314.train import read,save,digest,SEEDS,gradient

MAIN='peer'
NAMES=(MAIN,'window','oracle')
METHODS=NAMES+('agree','three','last')
STEPS=[(),(4,),(5,),(6,),(4,6),(5,7)]
NOISE=[()]+[tuple(range(i,i+k)) for i,k in product(range(3,9),(1,2))]


def train():
    return [list(t) for t in product(range(2),range(6),range(13),range(13))]


def material(rows,lag):
    v,t,a,b=np.array(rows).T
    clock=np.arange(1-lag,13)
    flips=np.asarray([[sum(i<=r for i in times)%2 for r in clock] for times in STEPS])
    noise=np.asarray([[int(r in times) for r in clock] for times in NOISE])
    truth=v[:,None]^flips[t]
    return truth^noise[a],truth^noise[b],truth


def courses(rng):
    raw=np.column_stack([rng.integers(n,size=128) for n in (2,6,13,13)])
    a,b,y=material(raw,0)
    padded=np.concatenate([a[:,:1],a[:,:1],a],axis=1)
    maj=(sum(padded[:,i:i+10] for i in range(5))>=3).astype(int)
    x=a[:,:10].T
    return {'peer':(x,b[:,:10].T),'window':(x,maj.T),'oracle':(x,y[:,:10].T)}


def fit_model(seed):
    rng=np.random.default_rng(seed)
    initial=[rng.normal(0,.15,shape) for shape in ((14,12),(13,))]
    params={k:[v.copy() for v in initial] for k in NAMES}
    first={k:[np.zeros_like(v) for v in initial] for k in params}
    second={k:[np.zeros_like(v) for v in initial] for k in params}
    trace={k:dict(loss=[],gradient=[]) for k in params}
    for step in range(1,601):
        for key,(x,y) in courses(rng).items():
            values=params[key]
            loss,grads=gradient(values,x,y)
            if step==1:
                for v,g in zip(values,grads):
                    idx=np.unravel_index(abs(g).argmax(),g.shape)
                    old=v[idx]
                    v[idx]=old+1e-5
                    hi=gradient(values,x,y)[0]
                    v[idx]=old-1e-5
                    lo=gradient(values,x,y)[0]
                    v[idx]=old
                    trace[key]['gradient'].append(float(abs((hi-lo)/2e-5-g[idx])))
                assert max(trace[key]['gradient'])<1e-6
            if step in (1,100,300,600):
                trace[key]['loss'].append(loss)
            for j,g in enumerate(grads):
                a=first[key][j]
                b=second[key][j]
                a*=.9
                a+=.1*g
                b*=.999
                b+=.001*g*g
                values[j]-=.01*(a/(1-.9**step))/(np.sqrt(b/(1-.999**step))+1e-8)
    return params,trace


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
