"""Train on fresh simulated worlds with separately permuted symbols and physical slots."""
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from reader_1269.train import read, save, digest, SEEDS
from depthorder_1380.train import batch, fit, MAIN, METHODS

WORLDS = range(16)
DEPTHS = (1, 3, 6, 10)


def world(index):
    rng = np.random.default_rng(8718100 + index)
    symbols = rng.permutation(6).tolist()
    slots = rng.permutation(6).tolist()
    examples = []
    for _ in range(192):
        facts = rng.permutation(4).tolist()[:3]
        while facts[1] == index%4:
            facts = rng.permutation(4).tolist()[:3]
        first, second = rng.integers(2, size=2).tolist()
        directions = [first, second, first^second]
        memory = [0]*6
        for slot,value in zip(slots, facts+directions, strict=True):
            memory[slot] = value
        start, other, last = rng.permutation(3).tolist()
        inner, outer = rng.permutation(3).tolist()[:2]
        side, final_side = rng.integers(2,size=2).tolist()
        temporary = facts[start] if directions[inner] == side else facts[other]
        target = temporary if directions[outer] == final_side else facts[last]
        short = [memory,symbols[start],symbols[3+inner],symbols[other],side,temporary]
        long = short[:-1]+[symbols[3+outer],symbols[last],final_side,target]
        examples.append([short,long])
    return dict(symbols=symbols, slots=slots, examples=examples)


def train():
    records = {}
    for index in WORLDS:
        scene = world(index)
        short, long = zip(*scene['examples'],strict=True)
        one, two = batch(short), batch(long)
        weights = {name:fit(83181+index,name,one,two) for name in METHODS}
        records[str(index)] = dict(scene=scene,models=weights)
    return dict(worlds=records)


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
