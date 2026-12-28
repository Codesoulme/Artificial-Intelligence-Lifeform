"""Rank a bounded set of partial explanations using frozen transition estimates."""
from pathlib import Path
import sys
import time
import math
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from clamped_1360.train import (SEEDS,read,save,digest,archive,tensors,local,teacher,
                                 matrix,pool,fresh,reuse,sampling,infer)
from pathjoins_1355.train import agree
MAIN='learned'
ARMS=(MAIN,'fixed','uniform','lex','random')


def train():
    return dict(test=8761610,order=9761610,sizes=[5,6],width=3,lengths=list(range(12,28)))


def episodes(size,cfg):
    rng=np.random.default_rng(cfg['test']+size)
    candidates=set(range(4**size))
    if size==5:
        old=list(fresh(5,archive('longread_1359','fit.json')))
        last=list(sampling(5,archive('clamped_1360','fit.json')))
        candidates.difference_update(p for p,_ in old)
        candidates.difference_update(p for p,*_ in last)
        assert len(candidates)==832
    bank=pool(size)
    for i,p in enumerate(rng.choice(sorted(candidates),96,replace=False).tolist()):
        ids=rng.choice(len(bank),2*size-3,replace=False).tolist()
        seq=[dict(start=int(rng.integers(2)),ops=rng.integers(size,size=n).tolist()) for n in cfg['lengths']]
        yield i,p,ids,seq
    if size==5:
        for i,folder,key,table,j,ix in [(96,'longread_1359','5/random/79',old,79,[0,1,9,11]),
                                       (97,'clamped_1360','5/random/75',last,75,[5])]:
            data=archive(folder,'282000.json.gz')[key]
            yield i,table[j][0],data['ids'],[table[j][-1][z] for z in ix]


def search(clauses,width,probs,method,u):
    n=len(probs)
    rng=np.random.default_rng(u)
    active=[{}]
    steps=[]
    def vector(x):
        return tuple(x.get(j,-1) for j in range(n))
    def rank(v):
        return -round(1e12*math.prod(float(probs[j]) if y else 1-float(probs[j])
                                    for j,y in enumerate(v) if y>=0))
    for clause in sorted(clauses,key=len):
        count=len(active)*len(clause)
        merged={vector(a|b) for a in active for b in clause if agree(a,b)}
        order=sorted(merged)
        if method=='random':
            order=[order[j] for j in rng.permutation(len(order))]
        elif method!='lex':
            order.sort(key=rank)
        steps.append(dict(checks=count,remaining=order[:width]))
        active=[{j:y for j,y in enumerate(v) if y>=0} for v in order[:width]]
    return steps


def readout(steps,seq):
    final=np.array(steps[-1]['remaining'])
    if not len(final):
        return 0,[500000]*len(seq)
    probs=np.where(final<0,.5,final)
    counts=2**(final<0).sum(1)
    return int(counts.sum()),[round(1e6*float(reuse(q,probs)@counts)/int(counts.sum())) for q in seq]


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
