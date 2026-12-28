"""Recover a sequence of adaptive questions solely from previously stored four-valued answers."""
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from reader_1269.train import read,save,digest,SEEDS
from opmatch_1388.train import SIDES,original,predict,pool,episode,oracle,previous_pool,previous

MAIN = 'live'
MODES = ('live','direct','single','random')


def source_cases():
    src = ROOT.parent/'opmatch_1388/results'
    assert digest(src/'fit.json')==read(src/'records.json')['fit.json']
    old = read(src/'fit.json')
    groups = [(i,s,r['updates'][s]) for i,r in enumerate(old['records']) for s in SIDES]
    count = lambda item:item[2]['policies']['expanded']['count']
    special = [(23,'both',old['diagnostic'])]
    selected = special+sorted(groups,key=count,reverse=True)[:5]+[g for g in groups if count(g)==0]
    assert len(selected)==8
    return selected


def enumerate_maps(edges,base):
    def visit(path):
        if len(path)==12:
            yield base[:12]+path
            return
        for slot in edges[len(path)]:
            if slot not in path:
                yield from visit(path+[slot])
    return list(visit([]))


def train():
    records = []
    for j,(index,side,record) in enumerate(source_cases()):
        menu = (pool if j else previous_pool)(index)[0]
        tables = enumerate_maps(record['edges'],record['selected']['balanced'])
        assert len(tables)==record['policies']['expanded']['count']
        votes = predict(np.array(tables),menu,np.array([0,1,0,0])).tolist() if tables else []
        records.append(dict(index=index,side=side,tables=tables,votes=votes))
    return dict(records=records)


def teacher(j,rec):
    index = rec['index']
    menus,world = (pool,episode) if j else (previous_pool,previous)
    layout = world(index)[0][SIDES.index(rec['side'])]
    return oracle(layout,menus(index)[0])


def replay(votes,values,order=None):
    remaining = list(range(len(votes)))
    log = []
    question = None
    for turn in range(7):
        if len(remaining)<2 or turn==6:
            break
        possible = np.asarray(votes)[remaining]
        counts = np.stack([(possible==k).sum(axis=0) for k in range(4)])
        costs = (counts*counts).sum(axis=0)
        if int(costs.min())==len(remaining)**2:
            break
        q = int(costs.argmin()) if order is None else int(order[turn])
        if turn==len(values):
            question = q
            break
        answer = values[turn]
        remaining = [k for k in remaining if votes[k][q]==answer]
        log.append([q,answer,len(remaining)])
    return dict(log=log,choice=remaining[0] if len(remaining)==1 else None,
                count=len(remaining),question=question)


def request(votes,values,ask,padding,order=None):
    q = replay(votes,values,order)['question']
    return padding if q is None else ask(q)


def comparison(j,record,random):
    order = np.random.default_rng(9618900+j).permutation(256) if random else None
    ask = teacher(j,record)
    values = []
    for turn in range(6):
        values.append(request(record['votes'],values,ask,(turn+j)%4,order))
    return replay(record['votes'],values,order)


def substitute(votes,value):
    q = replay(votes,[])['question']
    return (value+1)%4 if q is None else min(row[q] for row in votes if row[q]!=value)


def tasks(index,j,seed):
    layout = original(index%12)[1]
    rng = np.random.default_rng(9620000+seed+j)
    logical = rng.integers(4,size=(32,24))
    logical[:,1] = index%4
    logical[:,12:] %= 2
    memory = np.empty((13,32,24),int)
    memory[:,:,layout] = logical
    for k,slot in enumerate(layout[12:]):
        memory[k+1,:,slot] ^= 1
    return memory,rng.integers(12,24,size=(32,127)),rng.integers(12,size=(32,128))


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
