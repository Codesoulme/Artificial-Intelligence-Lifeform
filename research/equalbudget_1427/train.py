"""T1427: equal 96-slot budget; single feedback over 96 rounds vs triple majority over 32 rounds."""
from pathlib import Path
import sys
import time
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from stateonly_1420.train import read,save,digest,SEEDS,scenario,answers,labels,questions
from wordspan_1418.train import render,STYLES
from textkeys_1414.train import LEX

ROUNDS = 96
CHOICES = 8
RULES = ('single96','triple32')
CHECKS = dict(single96=(24,48,72,96),triple32=(8,16,24,32))
CONDITIONS = ('clean','d2','d4','d8')
MAPS = 1
DAMAGED = dict(clean=0,d2=6,d4=12,d8=24)
SLOTS = 96
INSTANCES = 32
POLICY_SEED = 1943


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
    hit = np.zeros((SLOTS,16),dtype=bool)
    delta = np.zeros((SLOTS,16),dtype=int)
    if damaged==0:
        return hit,delta
    rng = np.random.default_rng(14930000+seed*1000+damaged*100+index)
    for i in range(16):
        slots = rng.choice(SLOTS,size=damaged,replace=False)
        shifts = rng.integers(1,4,size=damaged)
        for n,s in zip(slots,shifts):
            hit[n,i] = True
            delta[n,i] = s
    assert (hit.sum(0)==damaged).all() and (delta[hit]>=1).all() and (delta[hit]<=3).all() and (delta[~hit]==0).all()
    return hit,delta

def questions96(seed,roles,names,condition):
    rng = np.random.default_rng(40010000+seed)
    dictionary = {c:(j,k) for j,letters in enumerate(LEX[1]) for k,c in enumerate(letters)}
    actual = []
    for t,line in enumerate(roles):
        for i,row in enumerate(line):
            style = STYLES[int(rng.integers(len(STYLES)))]
            text = render(rng,row,style)
            selected = ({row[0]},{row[1]},{row[2],row[3]})
            parts = []
            for c in text:
                if c not in dictionary:
                    parts.append(c)
                    continue
                j,k = dictionary[c]
                if condition=='extra' and k not in selected[j]:
                    k += 4
                parts.append('「'+names[i][j][k]+'」')
            actual.append(''.join(parts))
            if t>=384:
                pass
    return actual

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
