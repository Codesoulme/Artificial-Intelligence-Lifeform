"""Retrieve a learned table by agreement, then try bounded local repairs."""
from itertools import combinations
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from reader_1269.train import read, save, digest, SEEDS
from softbind_1384.train import world, batch, gradient

MAIN = 'repair'
MODES = (MAIN,'direct','warm','cold')
SIDES = ('same','fact','op','both')
PAIRS = [pair for start in (0,12) for pair in combinations(range(start,start+12),2)]


def original(index):
    names,places,examples = world(12,index)
    order = np.r_[np.unique(examples[:,-3:-1]),np.unique(examples[:,-4])]
    assert sorted(order)==list(range(24))
    return order,places[np.argsort(names)][order]


def archive():
    root = ROOT.parent/'softbind_1384/results'
    assert digest(root/'fit.json')==read(root/'records.json')['fit.json']
    fit = read(root/'fit.json')
    stored = []
    for index in range(12):
        order = original(index)[0]
        model = fit['records']['12/'+str(index)]['models']['learn']
        stored.append(np.argmax(model['weights'],axis=1)[order].tolist())
    assert len(set(map(tuple,stored)))==12
    return sorted(stored),np.array(fit['gates'])


def episode(index):
    source = original(index)[1]
    rng = np.random.default_rng(9218500+index)
    a,b = rng.permutation(12)[:2]
    c,d = rng.permutation(12)[:2]+12
    tables = np.tile(source,(4,1))
    for side in (1,3):
        tables[side,[a,b]] = source[[b,a]]
    for side in (2,3):
        tables[side,[c,d]] = source[[d,c]]
    rows = []
    for _ in range(6):
        left = rng.permutation(12)
        shift = int(rng.integers(1,12))
        for op in range(12):
            state = rng.integers(4,size=24)
            state[12:] %= 2
            while state[1]==index%4:
                state[1] = rng.integers(4)
            physical = np.empty_like(state)
            physical[source] = state
            rows.append([*physical,op+12,left[op],left[(op+shift)%12]])
    inputs = np.asarray(rows)
    labels = predict(tables,inputs,np.array([0,1,0,0]))
    return tables,inputs,labels


def predict(tables,inputs,gates):
    op,left,right = inputs[:,-3:].T
    k = np.arange(len(inputs))
    direction = gates[inputs[k,tables[:,op]]]
    term = np.where(direction,tables[:,right],tables[:,left])
    return inputs[k,term]


def repair(current,miss,inputs,feedback,gates):
    trace = []
    selected = current.copy()
    for _ in range(4):
        candidates = np.tile(selected,(len(PAIRS),1))
        for k,(a,b) in enumerate(PAIRS):
            candidates[k,[a,b]] = selected[[b,a]]
        costs = (predict(candidates,inputs,gates)!=feedback).sum(1)
        best = int(costs.min())
        tied = np.flatnonzero(costs==best)
        trace.append([miss,best,tied.tolist()])
        if best>=miss:
            break
        selected,miss = candidates[tied[0]],best
    return selected.tolist(),trace


def adapt(items,prior):
    scores = np.zeros((24,24))
    if prior is not None:
        scores[np.arange(24),prior] = np.log(69.)
    first,second = np.zeros_like(scores),np.zeros_like(scores)
    losses = []
    for step in range(1,81):
        loss,grad = gradient(scores,items)
        if step==1:
            losses.append(loss)
        first = .9*first+.1*grad
        second = .999*second+.001*grad**2
        scores -= .18*(first/(1-.9**step))/(np.sqrt(second/(1-.999**step))+1.e-8)
    losses.append(gradient(scores,items)[0])
    return scores.argmax(1).tolist(),losses


def update(bank,gates,inputs,feedback):
    costs = (predict(bank,inputs,gates)!=feedback).sum(1)
    best = int(costs.argmin())
    prior = bank[best]
    local,trace = repair(prior,int(costs[best]),inputs,feedback,gates)
    items = batch(np.column_stack([inputs,feedback]),gates)
    warm,a = adapt(items,prior)
    cold,b = adapt(items,None)
    return dict(costs=costs.tolist(),trace=trace,losses=dict(warm=a,cold=b),
                selected=dict(repair=local,direct=prior.tolist(),warm=warm,cold=cold))


def train():
    bank,gates = archive()
    records = []
    for index in range(12):
        _,inputs,labels = episode(index)
        updates = {side:update(np.asarray(bank),gates,inputs,y) for side,y in zip(SIDES,labels,strict=True)}
        records.append(dict(inputs=inputs.tolist(),answers=labels.tolist(),updates=updates))
    return dict(bank=bank,gates=gates.tolist(),records=records)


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
