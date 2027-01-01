"""Lock the public parameters inherited from T1420 and define the T1423 candidate stream and 64-slot feedback channel."""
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
RULES = ('once','twice')
CONDITIONS = ('clean','noisy')
MAPS = 4
INSTANCES = 64
DAMAGE = 8
POLICY_SEED = 1553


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


def channel(seed,index):
    rng = np.random.default_rng(14530000+seed*100+index)
    hit = np.zeros((INSTANCES,16),dtype=bool)
    delta = np.zeros((INSTANCES,16),dtype=int)
    for i in range(16):
        slots = rng.choice(INSTANCES,size=DAMAGE,replace=False)
        shifts = rng.integers(1,4,size=DAMAGE)
        for n,s in zip(slots,shifts):
            hit[n,i] = True
            delta[n,i] = s
    assert hit.sum()==DAMAGE*16 and (hit.sum(0)==DAMAGE).all()
    assert (delta[hit]>=1).all() and (delta[hit]<=3).all() and (delta[~hit]==0).all()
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
