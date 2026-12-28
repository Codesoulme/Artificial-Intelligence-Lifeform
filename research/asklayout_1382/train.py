"""Infer slot permutations from a bounded stream of answer-only demonstrations."""
from itertools import permutations
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from reader_1269.train import read, save, digest, SEEDS

MAIN = 'active'
LIMIT = 8
COUNT = 24
DEPTHS = (3, 7)
MODES = (MAIN, 'ordered')
CANDIDATES = np.array(list(permutations(range(6))))


def prior():
    folder = ROOT.parent / 'worlds_1381' / 'results'
    assert digest(folder/'fit.json') == read(folder/'records.json')['fit.json']
    return read(folder/'fit.json')['worlds']['0']['models']['course']['theta']


def synthesize(index):
    rng = np.random.default_rng(8818200 + index)
    symbols = rng.permutation(6).tolist()
    slots = rng.permutation(6).tolist()
    inputs, labels = [], []
    for _ in range(64):
        values = rng.permutation(4).tolist()[:3]
        while values[1] == index % 4:
            values = rng.permutation(4).tolist()[:3]
        x,y = rng.integers(2,size=2).tolist()
        bits = [x,y,x^y]
        state = [0]*6
        for position, value in zip(slots,values+bits,strict=True):
            state[position] = value
        op = int(rng.integers(3))
        left, right = rng.permutation(3).tolist()[:2]
        inputs.append([state, symbols[3+op], symbols[left], symbols[right]])
        labels.append(values[right] if bits[op] else values[left])
    return dict(symbols=symbols,slots=slots), inputs, labels


def forecasts(theta, inputs):
    gates = np.asarray(theta[36:])>0
    predictions = []
    for state, op, left, right in inputs:
        values = np.asarray(state)[CANDIDATES]
        predictions.append(np.where(gates[values[:,op]],values[:,right],values[:,left]))
    return np.asarray(predictions)


def ask(matrix, read_answer, mode):
    active = np.arange(len(CANDIDATES))
    log = []
    for step in range(LIMIT):
        if len(active) == 1:
            break
        if mode == MAIN:
            candidates = matrix[:,active]
            counts = np.stack([(candidates==k).sum(axis=1) for k in range(4)])
            sizes = (counts**2).sum(axis=0)
            if sizes.min() == len(active)**2:
                break
            query = int(sizes.argmin())
        else:
            query = step
        answer = read_answer(query)
        active = active[matrix[query,active] == answer]
        assert len(active)>0
        log.append([query,answer,len(active)])
    binding = CANDIDATES[active[0]].tolist() if len(active)==1 else None
    return dict(log=log,binding=binding)


def train():
    theta = prior()
    records = []
    for index in range(COUNT):
        _, inputs, labels = synthesize(index)
        proposed = forecasts(theta,inputs)
        answers = {mode:ask(proposed,labels.__getitem__,mode) for mode in MODES}
        records.append(dict(inputs=inputs,updates=answers))
    return dict(theta=theta,records=records)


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
