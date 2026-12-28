"""Local path constraints. The deployed inference routines never receive a candidate library."""
from pathlib import Path
from itertools import product
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from inversion_1353.train import SEEDS,read,save,digest,archive,ITEMS,features,logits
MAIN='guided'
ARMS=('direct','local','first',MAIN)


def train():
    return dict(seen=archive('inversion_1353','fit.json')['seen'],lengths=[4,6])


def paths(q,v):
    out=[]
    for mids in product((0,1),repeat=len(q['ops'])-1):
        a=q['start']
        edges={}
        for op,b in zip(q['ops'],mids+(v,)):
            j=op*2+a
            if j in edges and edges[j]!=b:
                break
            edges[j]=b
            a=b
        else:
            out.append(edges)
    return out


def agree(a,b):
    return all(b.get(j,v)==v for j,v in a.items())


def resolve(clauses):
    while True:
        if any(not row for row in clauses):
            return None
        update=[[p for p in row if all(any(agree(p,z) for z in other) for other in clauses)]
                for row in clauses]
        if update==clauses:
            break
        clauses=update
    result=[]
    for j in range(6):
        allowed=[v for v in (0,1) if all(any(p.get(j,v)==v for p in row) for row in clauses)]
        if not allowed:
            return None
        result.append(allowed)
    return result


def route(tables,q):
    possible=set()
    for table in tables:
        current={q['start']}
        for op in q['ops']:
            current={b for a in current for b in table[2*op+a]}
        possible.update(current)
    return next(iter(possible)) if len(possible)==1 else None


def solve(questions,answers,score,tests):
    clauses=[paths(q,v) for q,v in zip(questions,answers,strict=True)]
    base=resolve(clauses)
    unknown=[i for i,a in enumerate(base or []) if len(a)>1]
    methods={}
    for m in ARMS:
        pos=None
        if m=='direct':
            tables=[[[int(v>0)] for v in score]]
        elif m=='local' or not unknown:
            tables=[] if base is None else [base]
        else:
            pos=unknown[0] if m=='first' else min(unknown,key=lambda i:abs(score[i]))
            tables=[r for bit in (0,1) if (r:=resolve(clauses+[[{pos:bit}]])) is not None]
        methods[m]=dict(pos=pos,tables=tables,answers=[route(tables,q) for q in tests])
    return methods


def inputs(seed):
    old=archive('ordered_1352','fit.json')[seed]
    tracks=archive('ordered_1352','decisions.json.gz')[seed]['pop']
    model=archive('inversion_1353',seed+'.json.gz')
    index={(q['start'],tuple(q['ops'])):i for i,q in enumerate(ITEMS)}
    order=[index[x['start'],tuple(x['ops'])] for x in old['pool']]
    params=list(map(np.array,model['learned']['full']))
    return old['test'],[[order[i] for i in r['ids']] for r in tracks],params


def teacher(p,q):
    state=q['start']
    for op in q['ops']:
        state=(p>>(op*2+state))&1
    return state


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
    print('Locked split',len(result))
