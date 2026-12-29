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
    place = np.zeros((len(tables),256),int)
    ids = np.arange(len(tables))[:,None]
    q = np.arange(256)
    for _ in range(depth):
        op = nodes[q,place]
        place = place*2+1+state[q,tables[ids,op]]
    leaf = leaves[q,place-nodes.shape[1]]
    return state[q,tables[ids,leaf]]


def plan(predictions,random):
    differences = predictions[1:]!=predictions[:1]
    order = []
    coverage = np.zeros(66,int)
    for i in range(63):
        if coverage.min()>=3:
            break
        gains = differences[coverage<3].sum(0)
        gains[order] = -1
        next_q = i if random else int(gains.argmax())
        order.append(next_q)
        coverage += differences[:,next_q]
    return order


def run(dest,seed,fit):
    source = read(Path(__file__).resolve().parent.parent/'askstate_1389/results/fit.json')['records']
    results = []
    for r in fit['batches'][str(seed)]:
        tests = questions(seed,r['stream'],r['within'],source)
        bank = variants(r['proposal'])
        predictions = {name:answer(bank,item) for name,item in tests.items()}
        rankings = {name:plan(scores,False) for name,scores in predictions.items()}
        rankings['random'] = plan(predictions['deep'],True)
        results.append(dict(order=rankings,answers={name:m.tolist() for name,m in predictions.items()}))
    save(dest,str(seed)+'.json.gz',dict(seed=seed,results=results))
    print('Ranked held-out challenges',seed)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    destination, _, _, number, _, config = sys.argv[1:]
    run(Path(destination),int(number),read(Path(config)))
