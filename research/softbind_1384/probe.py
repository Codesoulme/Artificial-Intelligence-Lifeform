"""Probe frozen address weights on fresh full trees, intervening on every operator."""
from pathlib import Path
import sys

import numpy as np
from train import read,save,world


def tasks(n,index,seed):
    symbols,slots,_ = world(n,index)
    rng = np.random.default_rng(9160000+seed+100*n+index)
    state = rng.integers(4,size=(32,2*n))
    state[:,1] = index%4
    state[:,n:] %= 2
    memory = np.empty((n+1,32,2*n),int)
    memory[:,:,slots] = state
    for offset,pos in enumerate(slots[n:]):
        memory[offset+1,:,pos] ^= 1
    nodes = symbols[n:][rng.integers(n,size=(32,127))]
    leaves = symbols[:n][rng.integers(n,size=(32,128))]
    return memory,nodes,leaves


def traverse(memory,nodes,leaves,weights,gates):
    lookup = memory[:,:,np.argmax(weights,axis=1)]
    rows = np.arange(32)[:,None]
    values = lookup[:,rows,leaves]
    branches = gates[lookup[:,rows,nodes]]
    width = 64
    while width:
        values = np.where(branches[:,:,width-1:2*width-1],values[:,:,1::2],values[:,:,::2])
        width //= 2
    return values[:,:,0].tolist()


def run(dest,seed,fit):
    outputs = {}
    gates = np.asarray(fit['gates'])
    for key,record in fit['records'].items():
        n,index = map(int,key.split('/'))
        task = tasks(n,index,seed)
        outputs[key] = {m:traverse(*task,model['weights'],1-gates if m=='reverse' else gates)
                        for m,model in record['models'].items()}
    save(dest,str(seed)+'.json.gz',dict(seed=seed,outputs=outputs))
    print('Probed unseen trees',seed)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    destination, _, _, number, _, config = sys.argv[1:]
    run(Path(destination),int(number),read(Path(config)))
