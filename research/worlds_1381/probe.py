"""Query both subtrees with fresh four-valued facts and paired binary role reversals."""
from itertools import permutations, product
from pathlib import Path
import sys

import numpy as np
from train import DEPTHS, read, save


def cases(index, scene):
    held = index % 4
    facts = [list(row) for row in permutations(range(4),3) if row[1]==held]
    roles = [list(row) for row in product(range(2),repeat=3) if sum(row)%2==1]
    memory = np.array([values+bits for values in facts for bits in roles])
    states = np.repeat(memory[None,:,:],4,axis=0)
    for branch in range(1,4):
        states[branch,:,branch+2] ^= 1
    layout = np.empty_like(states)
    layout[:,:,scene['slots']] = states
    return layout


def generate(seed, index, depth, symbols):
    rng = np.random.default_rng(8818100+seed+100*index+depth)
    count = 24
    size = 2**depth
    nodes = np.array(symbols[3:])[rng.integers(3, size=(count,size-1))]
    leaves = np.array(symbols[:3])[rng.integers(3, size=(count,size))]
    return nodes, leaves


def traverse(memory, nodes, leaves, theta):
    places = np.array(theta[:36]).reshape(6,6).argmax(1)
    lookup = memory[:,:,places]
    direction = np.array(theta[36:])[lookup] > 0
    people = np.arange(len(nodes))[:,None]
    output = lookup[:,people,leaves]
    width = leaves.shape[1]//2
    while width:
        operators = nodes[:,width-1:2*width-1]
        right = direction[:,people,operators]
        output = np.where(right,output[:,:,1::2],output[:,:,::2])
        width //= 2
    return output[:,:,0].tolist()


def run(dest, seed, fit):
    panels = {}
    for name, record in fit['worlds'].items():
        index = int(name)
        scene = record['scene']
        states = cases(index,scene)
        results = {}
        for depth in DEPTHS:
            tree = generate(seed,index,depth,scene['symbols'])
            results[str(depth)] = {key:traverse(states,*tree,model['theta'])
                                   for key,model in record['models'].items()}
        panels[name] = dict(states=states.tolist(),results=results)
    save(dest,str(seed)+'.json.gz',dict(seed=seed,panels=panels))
    print('Evaluated fresh branching queries',seed)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    destination, _, _, number, _, config = sys.argv[1:]
    run(Path(destination),int(number),read(Path(config)))
