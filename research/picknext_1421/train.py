"""Lock the public parameters inherited from T1420 and define the T1421 candidate stream."""
from pathlib import Path
import sys
import time
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from stateonly_1420.train import read,save,digest,SEEDS,scenario,answers,labels,questions

ROUNDS = 96
CHOICES = 8
CHECKS = (16,32,48,64,96)
METHODS = ('active','random','first')
POLICY_SEED = 1433


def candidates(seed):
    rng = np.random.default_rng(14310000+seed)
    room = rng.integers(4,size=(ROUNDS,CHOICES))
    lamp = rng.integers(4,size=(ROUNDS,CHOICES))
    off = rng.integers(4,size=(ROUNDS,CHOICES,16))
    shift = rng.integers(1,4,size=(ROUNDS,CHOICES,16))
    on = (off+shift)%4
    roles = np.stack([np.repeat(room[:,:,None],16,2),np.repeat(lamp[:,:,None],16,2),off,on],-1)
    wave = np.random.default_rng(14320000+seed)
    obs = wave.integers(4,size=(ROUNDS,CHOICES,16,8))
    obs[...,4:] %= 2
    return roles,obs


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
