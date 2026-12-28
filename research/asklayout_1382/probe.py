"""Recall the same decision weights with a sequence of compact context bindings."""
from pathlib import Path
import sys

import numpy as np
from train import COUNT, DEPTHS, MAIN, MODES, ROOT, read, save, synthesize
from worlds_1381.probe import cases, generate, traverse


def adapted(theta, binding):
    if binding is None:
        return None
    scores = np.zeros((6,6))
    scores[np.arange(6),binding] = 1
    return scores.ravel().tolist()+theta[36:]


def scene_for(index):
    if index == COUNT:
        return read(ROOT.parent/'worlds_1381/results/fit.json')['worlds']['0']['scene']
    scene, _, _ = synthesize(index)
    return scene


def test(seed,index,theta):
    if theta is None:
        return None
    scene = scene_for(index)
    states = cases(index,scene)
    result = {}
    for depth in DEPTHS:
        nodes,leaves = generate(seed+70000,index,depth,scene['symbols'])
        result[str(depth)] = traverse(states,nodes,leaves,theta)
    return result


def run(dest,seed,fit):
    weights = fit['theta']
    ledger = {mode:{} for mode in MODES}
    original = test(seed,COUNT,weights)
    initial = []
    latest = weights
    for index,record in enumerate(fit['records']):
        for mode in MODES:
            ledger[mode][index] = record['updates'][mode]['binding']
        theta = adapted(weights,ledger[MAIN][index])
        initial.append(test(seed,index,theta))
        if theta is not None:
            latest = theta
    results = []
    for index in range(COUNT):
        recalled = {mode:test(seed,index,adapted(weights,ledger[mode][index])) for mode in MODES}
        results.append(dict(**recalled,immediate=initial[index],latest=test(seed,index,latest),
                            frozen=test(seed,index,weights)))
    old = dict(before=original,after=test(seed,COUNT,weights),latest=test(seed,COUNT,latest))
    assert fit['theta']==weights
    save(dest,str(seed)+'.json.gz',dict(seed=seed,results=results,old=old))
    print('Returned to old contexts after sequential binding',seed)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    destination, _, _, number, _, config = sys.argv[1:]
    run(Path(destination),int(number),read(Path(config)))
