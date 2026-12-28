"""Test trained gates with recorded fast-memory interventions, using readouts from T1378."""
from itertools import permutations
from pathlib import Path
import sys

import numpy as np
from train import DEPTHS, STARTS, LEAVES, OPERATORS, ROOT, read, save, digest, softmax


def load_memories(seed):
    directory = ROOT.parent/'twinrole_1378'/'results'
    filename = str(seed)+'.json.gz'
    assert read(directory/'records.json')[filename] == digest(directory/filename)
    source = read(directory/filename)
    result = []
    for step in [source['steps'][-1], *source['branches']]:
        result.append([np.asarray(record['score'][:6]).sum(axis=1).argmax(axis=1).tolist()
                       for record in step['reads']])
    return np.asarray(result)


def tasks(original):
    # Reuse the same queries before and after each intervention.
    rng = np.random.default_rng(8561792)
    pairs = np.tile(np.array(list(permutations(range(3),2))), (8,1))
    size = len(pairs)
    indices = np.arange(size)//6
    path = rng.integers(3,size=(max(DEPTHS),size))
    follow = original[indices,3+path]
    random = rng.integers(2,size=path.shape)
    repeated = np.tile(np.arange(size)%3,(max(DEPTHS),1))
    fixed = original[indices,3+repeated]
    return pairs, indices, dict(deep=(path,follow), mixed=(path,random), repeat=(repeated,fixed))


def models(fit):
    for key, model in fit['models'].items():
        yield 'hard'+key, model['theta'], True
        yield 'soft'+key, model['theta'], False
    yield 'shuffled',fit['shuffled']['theta'],True
    yield 'initial',fit['models'][str(STARTS[0])]['initial'],True


def forward(theta, hard, memory, task):
    pairs, indices, families = task
    params = np.array(theta)
    address = softmax(params[:36].reshape(6,6))
    if hard:
        address = np.eye(6)[address.argmax(1)]
    values = address @ np.eye(4)[memory]
    branch = values[:,:,OPERATORS,:] @ params[36:]
    right = (branch>0).astype(float) if hard else 1/(1+np.exp(-branch))
    start, other = (values[:,indices,np.asarray(LEAVES)[leaf],:] for leaf in pairs.T)
    output = {}
    for family, (operations, sides) in families.items():
        output[family] = {}
        current = start.copy()
        for depth, (operation, side) in enumerate(zip(operations,sides,strict=True),1):
            prob = right[:,indices,operation]
            weight = np.where(side,prob,1-prob)[...,None]
            current = weight*current + (1-weight)*other
            if depth in DEPTHS:
                assert np.isfinite(current).all()
                output[family][str(depth)] = current.argmax(-1).tolist()
    return output


def run(dest,seed,fit):
    memory = load_memories(seed)
    batch = tasks(memory[0])
    outputs = {key:forward(theta,hard,memory,batch) for key,theta,hard in models(fit)}
    save(dest,str(seed)+'.json.gz',dict(seed=int(seed),memory=memory.tolist(),outputs=outputs))
    print('Recorded counterfactual chain answers',seed)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    destination, _, _, number, _, config = sys.argv[1:]
    run(Path(destination),number,read(Path(config)))
