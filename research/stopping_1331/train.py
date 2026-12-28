"""Choose a single stopping threshold before the evaluation stream is generated."""
from pathlib import Path
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from acquisition_1330.train import (read,save,digest,SEEDS,CASES,fingerprint,Evidence,
                                     fit_model,tasks,memory,predict)
MAIN='adaptive'
GRID=(0,2000000,5000000,10000000,20000000,30000000,50000000,70000000,100000000,400000000)


def select(mem,models,candidates):
    _,p=mem.infer(models,candidates)['learned']
    entropy=-(p*np.log(np.maximum(p,1e-300))).sum(1)
    count=p.shape[1]
    scores=entropy-np.minimum(1,p[:,-1]*count)*np.log(count)
    return int(np.argmax(scores>=scores.max()-1e-10)),round(max(0.,float(scores.max()))*1e8)


def path(lessons,models,pool,answer,threshold):
    mem=memory(lessons)
    left=list(range(len(pool)))
    order=[]
    highs=[]
    for _ in range(4):
        j,value=select(mem,models,[pool[i] for i in left])
        highs.append(value)
        if value<=threshold:
            break
        i=left.pop(j)
        order.append(i)
        mem.write((pool[i],answer(i)),mem.version)
    return mem,order,highs


def actions(rows,models,questions):
    return memory(rows).infer(models,questions)['learned'][0]


def loss(answers,gold):
    return sum(1 if a<0 else 4*int(a!=y) for a,y in zip(answers,gold))


def calibrate(models):
    data={}
    for key,lessons,pool,labels,questions,gold,_,_ in tasks(dict(seed=861331,count=32,n=16,q=40)):
        _,order,highs=path(lessons,models,pool,labels.__getitem__,-1)
        active=lessons.copy()
        costs=[loss(actions(active,models,questions),gold)]
        for i in order:
            active.append((pool[i],labels[i]))
            costs.append(loss(actions(active,models,questions),gold))
        data[key]=dict(order=order,highs=highs,costs=costs)
    choices=[]
    for cut in GRID:
        cost=asks=0
        for row in data.values():
            n=next((i for i,v in enumerate(row['highs']) if v<=cut),4)
            cost+=row['costs'][n]+n
            asks+=n
        choices.append([cost,asks,cut])
    best=min(choices,key=lambda x:(x[0],x[1],-x[2]))
    return dict(data=data,choices=choices,threshold=best[2])


def train():
    frozen={}
    for seed in SEEDS:
        weights,_=fit_model(seed)
        frozen[str(seed)]=calibrate({'learned':weights['learned']})
    return dict(frozen=frozen,test=dict(seed=761331,count=64,n=16,q=40))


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
    print('Locked evaluation archives',len(result))
