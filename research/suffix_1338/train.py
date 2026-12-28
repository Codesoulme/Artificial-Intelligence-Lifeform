"""Matched suffix probes for the usable memory of a recurrent learner."""
from pathlib import Path
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from truststream_1337.train import (read,save,digest,SEEDS,fingerprint,sequence,
                                    forecast,loss_grad,fit_model as previous,quantize)
MAIN='switch'
CASES=('single','order')
LENGTHS=(0,2,4,8,16,32)


def train():
    return dict(seed=761338,count=256)


def tasks(fit):
    rng=np.random.default_rng(fit['seed'])
    for i in range(fit['count']):
        high=np.where(rng.permutation(12)<10,1.,-1.)
        tails={m:np.where(rng.permutation(m)<m//2,1.,-1.) for m in LENGTHS}
        for name,prefix in [('single',high),('order',np.r_[-high,high])]:
            yield f'{name}/{i}',np.stack([prefix,-prefix],1),tails


def sample(rng,rate):
    initial=rng.integers(2,size=96)
    flips=rng.random((15,96))<rate
    high=np.cumsum(np.vstack([initial,flips]),axis=0)%2==1
    obs=rng.random(high.shape)<np.where(high,.8,.2)
    truth=rng.random(high.shape)<np.where(high,.95,.2)
    return np.where(obs,1.,-1.),truth.astype(float)


def optimize(seed,rate):
    rng=np.random.default_rng(seed)
    params=[rng.normal(0,.18,shape) for shape in ((8,8),8,8,8,1)]
    avg=[0]*5
    sq=[0]*5
    trace=dict(loss=[],gradient=[])
    for i in range(1,641):
        batch=sample(rng,rate)
        loss,grads=loss_grad(params,*batch)
        if i in (1,160,320,640):
            trace['loss'].append(loss)
        if i==1:
            for w,g in zip(params,grads):
                loc=np.unravel_index(abs(g).argmax(),g.shape)
                val=w[loc]
                w[loc]=val+1e-5
                up=loss_grad(params,*batch)[0]
                w[loc]=val-1e-5
                down=loss_grad(params,*batch)[0]
                w[loc]=val
                trace['gradient'].append(float(abs(g[loc]-(up-down)/2e-5)))
            assert max(trace['gradient'])<1e-6
        for j,(w,g) in enumerate(zip(params,grads)):
            avg[j]=.9*avg[j]+.1*g
            sq[j]=.999*sq[j]+.001*g*g
            w-=.015*(avg[j]/(1-.9**i))/(np.sqrt(sq[j]/(1-.999**i))+1e-8)
    return params,trace


def fit_model(seed):
    runs=dict(switch=optimize(seed,.02),steady=optimize(seed,0.),previous=previous(seed))
    return {k:v[0] for k,v in runs.items()},{k:v[1] for k,v in runs.items()}


def predict(params,x,state=None):
    h=sequence(params,x,state)[1][-1]
    return forecast(params,h),h


def capture(p):
    return dict(scores=quantize(p),acts=(p>=.75).astype(int).tolist())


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
