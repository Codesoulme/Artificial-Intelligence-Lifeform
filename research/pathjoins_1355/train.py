"""Distinguish repeated-access constraints from cross-lesson consistency."""
from pathlib import Path
from itertools import product
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from pathcheck_1354.train import (SEEDS,read,save,digest,archive,features,logits,
                                  teacher,paths,agree,route)
from ordered_1352.train import predictions,select
MAIN='all'


def train():
    return dict(seeds=[3761550,4761550],sizes=[3,5],count=64)


def pool(size):
    return [dict(start=a,ops=list(w)) for n in (2,3) for a in range(2)
            for w in product(range(size),repeat=n)]


def cases(seed,cfg):
    u=cfg['seeds'][SEEDS.index(int(seed))]
    for size in cfg['sizes']:
        rng=np.random.default_rng(u+size)
        qs=pool(size)
        people=list(range(64)) if size==3 else rng.choice(1024,64,replace=False).tolist()
        if size==3:
            order=rng.permutation(len(qs))
            matrix=predictions(qs)[order]
        for p in people:
            tests=[]
            for n in range(4,12):
                a=int(rng.integers(2))
                w=rng.integers(size,size=n).tolist()
                while w==w[::-1]:
                    w=rng.integers(size,size=n).tolist()
                tests.extend([dict(start=a,ops=w),dict(start=a,ops=w[::-1])])
            fixed=rng.choice(len(qs),4 if size==3 else 7,replace=False).tolist()
            if size==3:
                ix=[]
                for _ in range(4):
                    ix.append(select(matrix,ix,matrix[ix,p]))
                yield 'active',size,p,order[ix].tolist(),tests
            yield 'random'+str(size),size,p,fixed,tests


def prune(clauses):
    while all(clauses):
        nxt=[[a for a in r if all(any(agree(a,b) for b in s) for s in clauses)] for r in clauses]
        if clauses==nxt:
            return clauses
        clauses=nxt
    return []


def domains(rows,size):
    if not rows:
        return None
    return [[v for v in [0,1] if all(any(a.get(i,v)==v for a in r) for r in rows)] for i in range(2*size)]


def merge(rows):
    keep=[{}]
    peak=1
    for row in rows:
        keep=[a|b for a in keep for b in row if agree(a,b)]
        peak=max(peak,len(keep))
    return keep,peak


def sticky(tables,q):
    ends=set()
    def step(t,a,mem):
        if len(ends)==2:
            return
        if t==len(q['ops']):
            ends.add(a)
            return
        j=2*q['ops'][t]+a
        for v in ([mem[j]] if j in mem else table[j]):
            step(t+1,v,mem if j in mem else mem|{j:v})
    for table in tables:
        step(0,q['start'],{})
    return next(iter(ends)) if len(ends)==1 else None


def union(answers):
    out=[]
    for col in zip(*answers,strict=True):
        resolved=set(col)-{None}
        assert len(resolved)<=1
        out.append(next(iter(resolved),None))
    return out


def solve(size,questions,answers,tests,scores):
    clauses=prune([paths(q,a) for q,a in zip(questions,answers,strict=True)])
    base=domains(clauses,size)
    unknown=[i for i,v in enumerate(base) if len(v)>1]
    positions=unknown or [None]
    arms={'first':positions[0]}
    if scores is not None:
        arms['guided']=min(positions,key=lambda i:abs(scores[i])) if unknown else None
    result={}
    trials=[]
    for pos in positions:
        tables=[base] if pos is None else [z for v in [0,1] if
                (z:=domains(prune(clauses+[[{pos:v}]]),size)) is not None]
        stable=[sticky(tables,q) for q in tests]
        trials.append(stable)
        for m,i in arms.items():
            if i==pos:
                result[m]=[route(tables,q) for q in tests]
                result[m+'Bound']=stable
    result['all']=union(trials)
    joined,peak=merge(clauses)
    exact=[[([d[j]] if j in d else [0,1]) for j in range(size*2)] for d in joined]
    result['joined']=[sticky(exact,q) for q in tests]
    return dict(result=result,positions=positions,arms=arms,trials=trials,peak=peak,merged=len(joined))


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
