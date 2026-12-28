"""Estimate transition dynamics on a new corpus and transfer between widths."""
from pathlib import Path
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from dependence_1344.train import (read,save,digest,SEEDS,fingerprint,reports,
                                  rounded,prepare,choose,decide,update)
MAIN='dynamic'
CASES=('steady','once','repeat')
ARMS=(MAIN,'fixed','four','eight','known','naive','rate','flag')


def train():
    return dict(seeds=[2761453,2761454],widths=[6,8],count=8192)


def evidence(rng,rates,k):
    yes=rng.random(rates.shape)<.55
    independent=rng.random(rates.shape)<np.where(yes,.55,.45/(k-1))
    return yes,independent|(rng.random(rates.shape)<rates)


def train_rate(seed,mu):
    rng=np.random.default_rng(seed+1500000)
    init=rng.integers(2,size=8192)
    flips=rng.random((23,8192))<.04
    high=np.vstack((init,flips)).cumsum(0)%2
    yes,same=evidence(rng,np.where(high,.9,.02),6)
    q=np.where(yes,mu,(1-mu)/5)
    z=(same-q)/(1-q)
    z-=z.mean()
    c1=float((z[1:]*z[:-1]).mean())
    c2=float((z[2:]*z[:-2]).mean())
    return dict(lag1=c1,lag2=c2,hazard=float(np.clip((1-c2/c1)/2,0.,.5)))


def model(seed):
    policy,z=prepare(seed)
    previous=read(ROOT.parent/'dependence_1344'/'results'/f'{seed}.json.gz')
    assert previous['model']==z and previous['policy']==policy
    return policy,z,train_rate(seed,z['mu'])


def streams(u,n,k):
    rng=np.random.default_rng(u+100000)
    high=rng.integers(2,size=n).astype(bool)
    rates=np.where(high,.9,.02)
    flag=rng.random(n)<rates
    states={}
    for name in CASES:
        t=np.arange(24)[:,None]
        swap={'steady':t<0,'once':t<12,'repeat':(t//6)%2==0}[name]
        branch=np.random.default_rng(u+100000)
        branch.integers(2,size=n)
        branch.random(n)
        states[name]=evidence(branch,np.where(high^swap,.9,.02),k)
    return states,rates,flag


def track(z,k,yes,same,rate,p=None):
    for j in range(len(yes)):
        state=update(z,k,yes[j:j+1],same[j:j+1],p)
        p=(1-rate)*state+rate*state[:,::-1]
    return p


def predict(z,state):
    return state[:,0]*z['l']+state[:,1]*z['h']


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
