"""Build fixed challenge sequences from proposal predictions alone."""
from pathlib import Path
import sys

import numpy as np
from train import variants,read,save
from opmatch_1388.train import original


def questions(seed,j,k,source):
    rng = np.random.default_rng(10019300+seed+100*j+k)
    x = rng.integers(4,size=(256,24))
    x[:,12:] %= 2
    index = source[j]['index']
    for values in x:
        while values[1]==index%4:
            values[1] = rng.integers(4)
    memory = np.empty_like(x)
    memory[:,original(index%12)[1]] = x
    tasks = {}
    for name,depth in [('flat',1),('deep',7)]:
        inner = rng.integers(12,24,size=(256,2**depth-1))
        outer = rng.integers(12,size=(256,2**depth))
        tasks[name] = (memory,inner,outer,depth)
    return tasks


def answer(tables,task):
    state,nodes,leaves,depth = task
    place = np.zeros((len(tables),len(state)),int)
    ids = np.arange(len(tables))[:,None]
    q = np.arange(len(state))
    for _ in range(depth):
        op = nodes[q,place]
        place = place*2+1+state[q,tables[ids,op]]
    leaf = leaves[q,place-nodes.shape[1]]
    return state[q,tables[ids,leaf]]


def construct(table,state):
    values = state[:,table]
    nodes = np.full((256,127),12,int)
    leaves = np.zeros((256,128),int)
    for q,row in enumerate(values):
        bit = int(row[12:].sum()<6)
        order = sorted(range(12,24),key=lambda a:row[a]!=bit)
        fact = q%12
        foil = next(((q+d)%12 for d in range(1,12) if row[(q+d)%12]!=row[fact]),fact)
        leaves[q,:] = foil
        node = 0
        for a in order[:7]:
            nodes[q,node] = a
            node = 2*node+1+row[a]
        leaves[q,node-127] = fact
    return state,nodes,leaves,7


def plan(predictions,search):
    diff = (predictions[1:]!=predictions[0]).T.astype(np.int16)
    best = None
    attempts = changes = 0
    for first in [None]+(list(range(16)) if search else []):
        attempts += 1
        order = [] if first is None else [first]
        counts = diff[order].sum(0)
        while len(order)<9:
            gains = diff[:,counts<3].sum(1)
            gains[order] = -1
            selected = int(gains.argmax())
            order.append(selected)
            counts += diff[selected]
        loss = int(np.maximum(3-counts,0).sum())
        for _ in range(9 if search else 0):
            if not loss:
                break
            # Adding a question removes one deficit from every still-deficient pair it covers.
            remain = 3-counts+diff[order]
            costs = np.maximum(remain,0).sum(1)[:,None]-(remain>0).astype(np.int16)@diff.T
            costs[:,order] = loss
            slot,q = map(int,np.unravel_index(costs.argmin(),costs.shape))
            if costs[slot,q]>=loss:
                break
            changes += 1
            loss = int(costs[slot,q])
            counts += diff[q]-diff[order[slot]]
            order[slot] = q
        if best is None or loss<best['loss']:
            best = dict(order=order,loss=loss)
        if not loss:
            break
    return dict(**best,attempts=attempts,changes=changes)


def run(dest,seed,fit):
    source = read(Path(__file__).resolve().parent.parent/'askstate_1389/results/fit.json')['records']
    results = []
    for r in fit['batches'][str(seed)]:
        deep = questions(seed,r['stream'],r['within'],source)['deep']
        bank = variants(r['proposal'])
        log = {}
        for name,task in [('deep',deep),('path',construct(bank[0],deep[0]))]:
            pred = answer(bank,task)
            for search in (False,True):
                record = plan(pred,search)
                record['answers'] = pred[:,record['order']].tolist()
                log[name+('_search' if search else '')] = record
        results.append(log)
    save(dest,str(seed)+'.json.gz',dict(seed=seed,results=results))
    print('Constructed challenge schedules',seed)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    destination, _, _, number, _, config = sys.argv[1:]
    run(Path(destination),int(number),read(Path(config)))
