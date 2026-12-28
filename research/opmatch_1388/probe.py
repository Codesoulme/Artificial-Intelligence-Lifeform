"""Evaluate identical query trees in the four possible environments."""
from pathlib import Path
import sys

import numpy as np
from train import read,save,original


def tasks(index,seed):
    layout = original(index%12)[1]
    rng = np.random.default_rng(9520000+seed+index)
    logical = rng.integers(4,size=(32,24))
    logical[:,1] = index%4
    logical[:,12:] %= 2
    memory = np.empty((13,32,24),int)
    memory[:,:,layout] = logical
    for k,slot in enumerate(layout[12:]):
        memory[k+1,:,slot] ^= 1
    return memory,rng.integers(12,24,size=(32,127)),rng.integers(12,size=(32,128))


def traverse(memory,nodes,leaves,table,gates):
    lookup = memory[:,:,table]
    rows = np.arange(32)[:,None]
    values = lookup[:,rows,leaves]
    branches = gates[lookup[:,rows,nodes]]
    width = 64
    while width:
        values = np.where(branches[:,:,width-1:2*width-1],values[:,:,1::2],values[:,:,::2])
        width //= 2
    return values[:,:,0].tolist()


def run(dest,seed,fit):
    results = []
    for index,row in enumerate(fit['records']):
        task = tasks(index,seed)
        results.append({side:{mode:traverse(*task,table,np.asarray(fit['gates']))
                              for mode,table in update['selected'].items()}
                        for side,update in row['updates'].items()})
    save(dest,str(seed)+'.json.gz',dict(seed=seed,results=results))
    print('Queried repaired tables',seed)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    destination, _, _, number, _, config = sys.argv[1:]
    run(Path(destination),int(number),read(Path(config)))
