"""Lock T1420 public parameters; T1424 candidate stream and 32-slot channels with three damage rates."""
from pathlib import Path
import sys
import time
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from stateonly_1420.train import read,save,digest,SEEDS,scenario,answers,labels,questions

ROUNDS = 32
CHOICES = 8
CHECKS = (8,16,24,32)
RULES = ('plain','half','scaled')
CONDITIONS = ('clean','d2','d4','d8')
MAPS = 2
DAMAGED = dict(clean=0,d2=2,d4=4,d8=8)
INSTANCES = 32
POLICY_SEED = 1643


def candidates(seed):
    rng = np.random.default_rng(14410000+seed)
    room = rng.integers(4,size=(ROUNDS,CHOICES))
    lamp = rng.integers(4,size=(ROUNDS,CHOICES))
    off = rng.integers(4,size=(ROUNDS,CHOICES,16))
    shift = rng.integers(1,4,size=(ROUNDS,CHOICES,16))
    on = (off+shift)%4
    roles = np.stack([np.repeat(room[:,:,None],16,2),np.repeat(lamp[:,:,None],16,2),off,on],-1)
    wave = np.random.default_rng(14420000+seed)
    obs = wave.integers(4,size=(ROUNDS,CHOICES,16,8))
    obs[...,4:] %= 2
    return roles,obs


def channel(seed,condition,index):
    damaged = DAMAGED[condition]
    hit = np.zeros((INSTANCES,16),dtype=bool)
    delta = np.zeros((INSTANCES,16),dtype=int)
    if damaged==0:
        return hit,delta
    rng = np.random.default_rng(14630000+seed*1000+damaged*100+index)
    for i in range(16):
        slots = rng.choice(INSTANCES,size=damaged,replace=False)
        shifts = rng.integers(1,4,size=damaged)
        for n,s in zip(slots,shifts):
            hit[n,i] = True
            delta[n,i] = s
    assert (hit.sum(0)==damaged).all() and (delta[hit]>=1).all() and (delta[hit]<=3).all() and (delta[~hit]==0).all()
    return hit,delta


def train():
    src = ROOT.parent/'stateonly_1420/results'
    assert digest(src/'fit.json')==read(src/'records.json')['fit.json']
    return read(src/'fit.json')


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
    print('Locked instructions',len(result))
