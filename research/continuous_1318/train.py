"""Train a continuous recurrent filter from noisy observations."""
from pathlib import Path
import time
import sys
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from relative_1317.train import read,save,digest,SEEDS,gradient

MAIN='joint'
NAMES=(MAIN,'pool','direct')
CASES={'slow':.02,'base':.08,'fast':.24,'copy':.08}


def stream(raw,rate):
    events=raw[0]<rate
    events[0]=raw[0,0]<.5
    y=events.cumsum(axis=0)%2
    errors=np.zeros(raw[1:].shape,dtype=int)
    errors[:,0]=raw[1:,0]<4/29
    for i in range(1,len(y)):
        errors[:,i]=raw[1:,i]<np.where(errors[:,i-1],.5,.08)
    a,b,c=errors^y
    return a,b,c,y


def train():
    raw=np.random.default_rng(761318).random((4,128,128))
    fit={}
    for m,r in CASES.items():
        a,b,_,y=stream(raw,r)
        fit[m]=dict(a=a.tolist(),b=(a if m=='copy' else b).tolist(),truth=y.tolist())
    return fit


def features(a,b,name):
    l,r=2*a-1,2*b-1
    if name=='pool':
        l=r=(l+r)*.5
    return np.stack([l,r,a!=b,np.ones_like(a)],axis=-1)


def estimate(rng):
    a,b,_,_=stream(rng.random((4,24,8192)),.08)
    d=np.mean(a!=b)
    return float(.5*(1-np.sqrt(max(0,1-2*d))))


def courses(rng,rate):
    a,b,c,_=stream(rng.random((4,24,64)),.08)
    return {m:(features(a,b,m),c,np.full(24,0. if m=='direct' else rate)) for m in NAMES}


def fit_model(seed):
    rng=np.random.default_rng(seed)
    initial=[rng.normal(0,.15,shape) for shape in ((16,12),(13,))]
    rates=estimate(rng)
    params={k:[v.copy() for v in initial] for k in NAMES}
    first={k:[np.zeros_like(v) for v in initial] for k in params}
    second={k:[np.zeros_like(v) for v in initial] for k in params}
    trace={k:dict(rate=rates if k!='direct' else 0.,loss=[],gradient=[]) for k in params}
    for step in range(1,451):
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
            if step in (1,100,300,450):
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
