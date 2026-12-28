"""Run learned discrete choices on chains with varied foil values and paired effects."""
from itertools import permutations
from pathlib import Path
import sys

import numpy as np
from train import ROOT, read, save, DEPTHS, LEAVES, OPERATORS, digest


def load(seed):
    parent = ROOT.parent/'twinrole_1378'/'results'
    name = str(seed)+'.json.gz'
    assert digest(parent/name)==read(parent/'records.json')[name]
    data = read(parent/name)
    return np.array([[np.asarray(r['score'][:6]).sum(axis=1).argmax(1).tolist()
                      for r in step['reads']] for step in [data['steps'][-1], *data['branches']]])


def panel(memory, depth):
    rng = np.random.default_rng(8561800+depth)
    people = np.repeat(np.arange(8),6)
    start, foil, alternate = np.tile(list(permutations(range(3))), (8,1)).T
    pivotal = np.arange(48)%3
    filler = (pivotal + 1) % 3
    positions = rng.integers(depth,size=48)
    ops = np.tile(filler,(depth,1))
    ops[positions,np.arange(48)] = pivotal
    distractors = np.where(rng.integers(2,size=ops.shape),foil,alternate)
    # Counterbalance whether the initial state selects the long path.
    sides = memory[0,people,3+ops].copy()
    invert = (np.arange(48)//3)%2
    sides[positions,np.arange(48)] ^= invert
    return people,start,ops,distractors,sides


def predict(theta, memory, query):
    people,start,ops,distractors,sides = query
    locations = np.array(theta[:36]).reshape(6,6).argmax(1)
    fetched = memory[:,:,locations]
    values = fetched[:,:,LEAVES]
    direction = np.array(theta[36:])[fetched[:,:,OPERATORS]]>0
    answer = values[:,people,start]
    for symbol,alternative,side in zip(ops,distractors,sides,strict=True):
        keep = direction[:,people,symbol] == side
        answer = np.where(keep,answer,values[:,people,alternative])
    return answer.tolist()


def run(dest,seed,fit):
    memory = load(seed)
    results = {}
    for depth in DEPTHS:
        query = panel(memory,depth)
        results[str(depth)] = {name:{key:predict(model['theta'],memory,query) for key,model in group.items()}
                               for name,group in fit['models'].items()}
    save(dest,str(seed)+'.json.gz',dict(seed=int(seed),memory=memory.tolist(),outputs=results))
    print('Checked paired schedule effects',seed)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    destination, _, _, number, _, config = sys.argv[1:]
    run(Path(destination),number,read(Path(config)))
