"""Train a continuous recurrent filter from noisy observations."""
from pathlib import Path
import time
import sys
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from continuous_1318.train import read,save,digest,SEEDS,gradient

from continuous_1318.train import stream,estimate

MAIN='stats'
NAMES=(MAIN,'mixed','fixed')
CASES={'slow':.02,'base':.08,'fast':.24,'copy':.08}


def train():
    raw=np.random.default_rng(761319).random((4,128,96))
    fit={}
    for m,r in CASES.items():
        a,b,_,y=stream(raw,r)
        fit[m]=dict(a=a.tolist(),b=(a if m=='copy' else b).tolist(),truth=y.tolist())
    return fit


def features(a,b,name):
    diff=a!=b
    disagree=np.zeros_like(a,float)
    speed=np.zeros_like(a,float)
    if name==MAIN:
        t=np.arange(1,len(a)+1)[:,None]
        disagree=diff.cumsum(axis=0)/t
        changes=(a[1:]!=a[:-1]).astype(int)+(b[1:]!=b[:-1])
        speed[1:]=changes.cumsum(axis=0)/(2*t[:-1])
    return np.stack([2*a-1,2*b-1,diff,np.ones_like(a),disagree,speed],axis=-1)


def courses(rng,rate):
    raw=rng.random((4,32,64))
    theta=np.array([.01,.05,.12,.30])[rng.integers(4,size=64)]
    copy=rng.integers(4,size=64)==0
    a,b,c,_=stream(raw,theta)
    b=np.where(copy,a,b)
    first,second,third,_=stream(raw,.08)
    e=np.full(32,rate)
    return {MAIN:(features(a,b,MAIN),c,e),'mixed':(features(a,b,'mixed'),c,e),
            'fixed':(features(first,second,'fixed'),third,e)}


def fit_model(seed):
    rng=np.random.default_rng(seed)
    initial=[rng.normal(0,.15,shape) for shape in ((18,12),(13,))]
    rates=estimate(rng)
    params={k:[v.copy() for v in initial] for k in NAMES}
    first={k:[np.zeros_like(v) for v in initial] for k in params}
    second={k:[np.zeros_like(v) for v in initial] for k in params}
    trace={k:dict(rate=rates,loss=[],gradient=[]) for k in params}
    for step in range(1,601):
        for key,(x,y,r) in courses(rng,rates).items():
            values=params[key]
            loss,grads=gradient(values,x,y,r)
            if step==1:
                for v,g in zip(values,grads):
                    idx=np.unravel_index(abs(g).argmax(),g.shape)
                    old=v[idx]
                    v[idx]=old+1e-5
                    hi=gradient(values,x,y,r)[0]
                    v[idx]=old-1e-5
                    lo=gradient(values,x,y,r)[0]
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
