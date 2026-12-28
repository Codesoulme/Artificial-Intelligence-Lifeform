"""Persistent per-pair filtering with an unsupervised distribution of transition rates."""
from pathlib import Path
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from dynamics_1345.train import (read,save,digest,SEEDS,fingerprint,reports,rounded,
                                 model as previous,choose,decide,track,predict,update,evidence)
MAIN='personal'
GRID=np.array([0.,.08,.16,.24])
ARMS=(MAIN,'uniform','average','fixed','four','eight','shift','oracle','flag')


def train():
    return dict(seeds=[2761463,2761464],widths=[6,8],count=16384)


def history(seed,n,k):
    rng=np.random.default_rng(seed)
    rate=.16*rng.integers(2,size=n)
    init=rng.integers(2,size=n)
    events=rng.random((32,n))<rate
    states=np.vstack([init,events]).cumsum(0)%2
    prob=np.where(states,.90,.02)
    yes,same=evidence(rng,prob[:-1],k)
    return yes,same,rate,events,rng.random(n)<prob[-1]


def step(z,k,state,yes,same):
    q=np.where(yes,z['mu'],(1-z['mu'])/(k-1))
    r=np.array([z['l'],z['h']])
    match=r+q[:,None]*(1-r)
    w=state*np.where(same[:,None],match,1-match)[:,None,:]
    return w*(1-GRID[:,None])+w[:,:,::-1]*GRID[:,None]


class PairMemory:
    def __init__(self,z,k,n,weights):
        self.z=z
        self.k=k
        self.state=np.tile(np.array(weights)[:,None]*[1-z['frac'],z['frac']],(n,1,1))

    def observe(self,index,yes,same):
        assert len(set(index))==len(index)
        state=step(self.z,self.k,self.state[index],yes,same)
        self.state[index]=state/state.sum((1,2),keepdims=True)

    def restore(self,index,states):
        a=np.array(states)
        assert a.shape==(len(index),4,2) and (a>=0).all()
        assert np.max(abs(a.sum((1,2))-1))<1e-11
        self.state[index]=a

    def forecast(self):
        return predict(self.z,self.state.sum(1)),self.state.sum(2)@GRID


def fit(seed):
    policy,z,previous_fit=previous(seed)
    raw=read(ROOT.parent/'dynamics_1345'/'results'/f'{seed}.json.gz')
    assert (policy,z,previous_fit)==(raw['policy'],raw['model'],raw['learning'])
    yes,same=history(seed+1700000,8192,6)[:2]
    state=PairMemory(z,6,8192,[1.]*4).state
    for a,b in zip(yes,same):
        state=step(z,6,state,a,b)
    lik=state.sum(2)
    prior=np.full(4,.25)
    trace=[]
    for i in range(33):
        joint=lik*prior
        norm=joint.sum(1,keepdims=True)
        trace.append(float(np.log(norm).sum()))
        if i<32:
            prior=(joint/norm).mean(0)
    assert np.min(np.diff(trace))>=-1e-7
    return dict(policy=policy,z=z,uniform=previous_fit['hazard'],weights=prior.tolist(),trace=trace)


def advance(mem,yes,same,interleaved=False):
    idx=np.arange(len(mem.state))
    for t,(a,b) in enumerate(zip(yes,same)):
        order=np.roll(idx[::-1],t) if interleaved else idx
        for block in np.array_split(order,5 if interleaved else 1):
            mem.observe(block,a[block],b[block])
    return mem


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
