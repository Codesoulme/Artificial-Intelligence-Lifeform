"""Train a symmetric recurrent filter from noisy observations."""
from pathlib import Path
import time
import sys
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from peer_1315.train import read,save,digest,SEEDS,train,material

MAIN='corrected'
NAMES=(MAIN,'direct','oracle')
METHODS=(*NAMES,'peer')


def estimate(rng):
    batch=np.column_stack([rng.integers(n,size=8192) for n in (2,6,13,13)])
    a,b,_=material(batch,0)
    d=np.mean(a[:,:10]!=b[:,:10],axis=0)
    return (1-np.sqrt(np.maximum(0,1-2*d)))*.5


def courses(rng,rates):
    raw=np.column_stack([rng.integers(n,size=128) for n in (2,6,13,13,13)])
    a,b,y=material(raw[:,:4],0)
    c=material(raw[:,[0,1,4,3]],0)[0][:,:10].T
    x=(a+b)[:,:10].T
    zero=np.zeros(10)
    return {MAIN:(x,c,rates),'direct':(x,c,zero),'oracle':(x,y[:,:10].T,zero)}


def gradient(values,x,y,rates):
    w,v=values
    old=np.zeros((x.shape[1],12))
    steps=[]
    loss=0.
    for bits,goal,rate in zip(x,y,rates):
        a=np.column_stack([old,bits-1,bits==1,np.ones(len(bits))])
        old=np.tanh(a@w)
        p=1/(1+np.exp(-(old@v[:-1]+v[-1])))
        q=rate+(1-2*rate)*p
        assert np.all((0<q)&(q<1))
        loss-=(goal*np.log(q)+(1-goal)*np.log1p(-q)).sum()
        e=(q-goal)*(1-2*rate)*p*(1-p)/(q*(1-q))
        steps.append((a,old,e))
    back=np.zeros_like(old)
    dw=np.zeros_like(w)
    dv=np.zeros_like(v)
    for a,h,e in reversed(steps):
        dv[:-1]+=h.T@e
        dv[-1]+=e.sum()
        delta=(back+e[:,None]*v[:-1])*(1-h*h)
        dw+=a.T@delta
        back=delta@w[:12].T
    return float(loss/y.size),[dw/y.size,dv/y.size]


def fit_model(seed):
    rng=np.random.default_rng(seed)
    initial=[rng.normal(0,.15,shape) for shape in ((15,12),(13,))]
    rates=estimate(rng)
    params={k:[v.copy() for v in initial] for k in NAMES}
    first={k:[np.zeros_like(v) for v in initial] for k in params}
    second={k:[np.zeros_like(v) for v in initial] for k in params}
    trace={k:dict(rates=rates.tolist(),loss=[],gradient=[]) for k in params}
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
