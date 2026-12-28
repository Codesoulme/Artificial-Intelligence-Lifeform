"""Delayed labels rely only on observation windows. The oracle is a separate control."""
from itertools import product
from pathlib import Path
import time
import sys
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from timing_1313.train import read,save,digest,SEEDS,draw,samples,gradient,train as old_cases

MAIN='multi'
NAMES=('early','late',MAIN,'oracle')
METHODS=NAMES+('last','vote','agree')


def generate(init,events,n):
    truth=np.full(n,init,dtype=int)
    noise=np.zeros(n,dtype=int)
    for start,d in events:
        if d==3:
            truth[start-1:]^=1
        else:
            noise[start-1:start-1+d]^=1
    return (truth^noise).tolist(),truth.tolist()


def train():
    tests=old_cases()
    for value,start,gap,d,e in product(range(2),(6,16),(2,3,5,8),(1,2,3),(1,2,3)):
        key=f'multi/{value}/{start}/{gap}/{d}/{e}'
        tests[key]=generate(value,[(start,d),(start+gap,e)],start+gap+6)[0]
    for v,a in product(range(2),(6,16)):
        tests[f'long/{v}/{a}']=[v]*(a-1)+[1-v]*3+[v]*4
    return tests


def delayed(obs):
    padded=np.vstack([obs[[0,0]],obs])
    return (sum(padded[i:i+9] for i in range(5))>=3).astype(int)


def double_batch(rng):
    init=rng.integers(2,size=128)
    a=rng.integers(3,6,size=128)
    b=a+rng.integers(2,5,size=128)
    d,e=rng.integers(1,4,size=(2,128))
    truth=np.tile(init,(11,1))
    noise=np.zeros_like(truth)
    for start,kind in ((a,d),(b,e)):
        age=np.arange(1,12)[:,None]-start
        truth^=(age>=0)&(kind==3)
        noise^=(age>=0)&(age<kind)&(kind!=3)
    return truth^noise,truth[:9],(init,a,b,d,e)


def courses(rng,stream):
    raw=draw(rng)
    out={}
    for key,shift in [('early',0),('late',2)]:
        obs,targets=samples(raw,shift)
        seq=np.vstack([obs,targets['future'][-2:]])
        out[key]=obs,delayed(seq)
    seq,truth,_=double_batch(stream)
    out['multi']=seq[:9],delayed(seq)
    out['oracle']=seq[:9],truth
    return out


def fit_model(seed):
    rng=np.random.default_rng(seed)
    stream=np.random.default_rng(seed+61314)
    initial=[rng.normal(0,.15,shape) for shape in ((14,12),(13,))]
    params={k:[v.copy() for v in initial] for k in NAMES}
    first={k:[np.zeros_like(v) for v in initial] for k in params}
    second={k:[np.zeros_like(v) for v in initial] for k in params}
    trace={k:dict(loss=[],gradient=[]) for k in params}
    for step in range(1,601):
        for key,(x,y) in courses(rng,stream).items():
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
