"""Compare original scores, changes, held-out calibration and assignment priors."""
from itertools import permutations
from pathlib import Path
import sys
import numpy as np
from train import read,save,archive,features,MODES,WRITES,task,answer


def decode(initial,post,model,n):
    x = (features(initial,post)-model['mean'])/model['scale']
    scores = dict(native=post,before=initial,delta=post-initial,
                  learn=x@model['learn'],shuffle=x@model['shuffle'])
    tables = {}
    for mode in MODES:
        v = scores[mode.split('_')[0]]
        out = v.argmax(2)
        if mode=='delta' or mode=='delta_perm':
            out = np.where((v==0).all(2),initial.argmax(2),out)
        if mode.endswith('_perm'):
            candidates = np.array(list(permutations(range(4))))
            for j in range(0,n,4):
                weights = v[:,j+np.arange(4),candidates].sum(-1)
                out[:,j:j+4] = candidates[weights.argmax(1)]
        tables[mode] = out.tolist()
    return tables


def run(dest,seed,fit):
    model = fit[str(seed)]
    assert model['source']!=seed
    logs = archive(f'{seed}.json.gz')
    initial = np.array(logs['initial']['scores'])
    results = {}
    for kind in WRITES:
        steps = [decode(initial,np.array(row['scores']),model,8 if i==0 else 16)
                 for i,row in enumerate(logs['results'][kind]['history'])]
        answers = {m:[answer(task(seed,j),np.array(steps[2][m])[:,8*j:8*j+8]).tolist()
                      for j in (0,1)] for m in MODES}
        results[kind] = dict(steps=steps,answers=answers)
    save(dest,str(seed)+'.json.gz',dict(seed=seed,results=results))
    print('Decoded frozen trajectories',seed)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    destination, _, _, number, _, config = sys.argv[1:]
    run(Path(destination),int(number),read(Path(config)))
