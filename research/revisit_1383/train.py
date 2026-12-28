"""Identify revisits from answer-only observations using a prior over saved layouts."""
from itertools import combinations
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from reader_1269.train import read, save, digest, SEEDS
from asklayout_1382.train import CANDIDATES, forecasts, synthesize

MAIN = 'weighted'
MODES = (MAIN, 'uniform', 'closed', 'ordered')
DEPTHS = (3, 7)
LIMIT = 6


def archive():
    base = ROOT.parent/'asklayout_1382/results'
    assert digest(base/'fit.json') == read(base/'records.json')['fit.json']
    previous = read(base/'fit.json')
    known = [r['updates']['active']['binding'] for r in previous['records']]
    assert len(set(map(tuple,known))) == 24
    return previous['theta'], known


def paired_layouts(index, known):
    scene = synthesize(index)[0]
    order = scene['slots']
    symbols = scene['symbols']
    original = [order[symbols.index(k)] for k in range(6)]
    assert original == known[index]
    pairs = list(combinations(symbols[3:], 2))
    for shift in range(3):
        left, right = pairs[(index+shift)%3]
        changed = original.copy()
        changed[left],changed[right] = changed[right],changed[left]
        if changed not in known:
            return scene,original,changed
    raise ValueError('No unused swap')


def menu(index, scene):
    rng = np.random.default_rng(8861830+index)
    leaves = scene['symbols'][:3]
    operators = scene['symbols'][3:]
    items = []
    for _ in range(64):
        facts = rng.permutation(4).tolist()[:3]
        while facts[1] == index%4:
            facts = rng.permutation(4).tolist()[:3]
        x,y = rng.integers(2,size=2).tolist()
        memory = [0]*6
        for slot,value in zip(scene['slots'],facts+[x,y,x^y],strict=True):
            memory[slot] = value
        operator = int(rng.choice(operators))
        left, right = rng.permutation(leaves).tolist()[:2]
        items.append([memory,operator,left,right])
    return items


def answer(mapping, item):
    state,operator,left,right = item
    return state[mapping[right if state[mapping[operator]] else left]]


def identify(predictions, familiar, ask, mode):
    remaining = np.flatnonzero(familiar) if mode=='closed' else np.arange(len(predictions[0]))
    history = []
    for step in range(LIMIT):
        if len(remaining)<=1:
            break
        if mode=='ordered':
            question = step
        else:
            weights = np.ones(len(remaining),dtype=np.int64)
            if mode==MAIN:
                weights[familiar[remaining]] = 29
            subset = predictions[:,remaining]
            mass = np.array([np.sum((subset==value)*weights,axis=1) for value in range(4)])
            costs = np.sum(mass*mass,axis=0)
            question = int(costs.argmin())
            if costs[question] == weights.sum()**2:
                break
        reply = ask(question)
        remaining = remaining[predictions[question,remaining]==reply]
        history.append([question,reply,len(remaining),int(familiar[remaining].sum())])
    picked = CANDIDATES[remaining[0]].tolist() if len(remaining)==1 else None
    return dict(log=history, binding=picked)


def train():
    theta, known = archive()
    registered = set(map(tuple, known))
    familiar = np.array([tuple(row) in registered for row in CANDIDATES])
    records = []
    for index in range(len(known)):
        scene,original,changed = paired_layouts(index,known)
        questions = menu(index,scene)
        predictions = forecasts(theta,questions)
        paths = []
        for mapping in (original,changed):
            replies = [answer(mapping,item) for item in questions]
            paths.append({mode:identify(predictions,familiar,replies.__getitem__,mode) for mode in MODES})
        records.append(dict(inputs=questions, paths=paths))
    return dict(records=records,theta=theta,known=known)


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
