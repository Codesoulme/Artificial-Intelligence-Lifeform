"""Factor the onset distribution and the prediction target on orthogonal keys."""
from pathlib import Path
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from subsequent_1312.train import read,save,digest,SEEDS,fit_model as reference

MAIN='future'
LABELS=('next',MAIN,'latent')
SHIFTS=(0,2)
STARTS=(6,9,16,30)


def train():
    cases={}
    for v in (0,1):
        cases[str(v)]=[v]*36
        for start in STARTS:
            for path,duration in [('change',7),('burst',2)]:
                cases[f'{v}/{start}/{path}']=[v]*(start-1)+[1-v]*duration+[v]*(7-duration)
    return cases


def draw(rng):
    rng.normal(size=(32,4,48))
    init=rng.integers(2,size=(32,4)).ravel()
    start=rng.integers(3,7,size=(32,4)).ravel()
    kind=rng.integers(4,size=(32,4)).ravel()
    rng.random((10,4))
    return init,start,kind


def samples(raw,shift):
    init,start,kind=raw
    age=np.arange(11)[:,None]-(start+shift)
    present=(age>=0)&(kind==3)
    obs=init^(present|((age>=0)&(age<kind)))
    return obs[:9],dict(next=obs[1:10],future=obs[2:11],latent=init^present[:9])


def gradient(values,x,y):
    w,v=values
    old=np.zeros((x.shape[1],12))
    steps=[]
    loss=0.
    for bits,goal in zip(x,y):
        a=np.column_stack([old,2*bits-1,np.ones(len(bits))])
        old=np.tanh(a@w)
        logits=old@v[:-1]+v[-1]
        loss+=(np.logaddexp(0,logits)-logits*goal).sum()
        e=1/(1+np.exp(-logits))-goal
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
    initial=[rng.normal(0,.15,shape) for shape in ((14,12),(13,))]
    params={f'{s}/{m}':[v.copy() for v in initial] for s in SHIFTS for m in LABELS}
    first={k:[np.zeros_like(v) for v in initial] for k in params}
    second={k:[np.zeros_like(v) for v in initial] for k in params}
    trace={k:dict(loss=[],gradient=[]) for k in params}
    for step in range(1,601):
        raw=draw(rng)
        for shift in SHIFTS:
            x,targets=samples(raw,shift)
            for m,y in targets.items():
                key=f'{shift}/{m}'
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
