"""Train from two bag-level presence labels; no location labels are used."""
from pathlib import Path
import sys
import time
import random
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from absence_1302.train import read,save,digest,SEEDS,snapshot,objects

MAIN='free'
MODELS=(MAIN,'fixed')


def source(name):
    p=ROOT.parent/name/'results'
    assert digest(p/'fit.json')==read(p/'records.json')['fit.json']
    return read(p/'fit.json')


def train():
    return dict(snap=source('absence_1302'),noise=source('pooling_1301'))


def features(x,links,s):
    z=[0]*4
    for i,j in enumerate(links):
        z[2*((x>>i)&1)+((s>>j)&1)]+=1
    return z+[1]


def history():
    rng=random.Random(61303)
    rows=[]
    labels=[]
    for _ in range(4096):
        p=rng.sample(range(4),4)
        x=rng.randrange(16)
        y=sum(2**j for i,j in enumerate(p) if (x>>i)&1)
        for label in range(2):
            present=rng.randrange(2)
            codes=rng.sample([s for s in range(16) if s!=y],6)
            if present:
                codes[rng.randrange(6)]=y
            rows.append([features(x,p,s) for s in codes])
            labels.append(present)
    return np.array(rows,float),np.array(labels,float)


def learn(seed):
    x,y=history()
    models={}
    losses={}
    for name in MODELS:
        rng=np.random.default_rng(seed)
        mask=np.array([0,1,1,0,1] if name=='fixed' else [1]*5)
        w=rng.normal(0,.05,5)*mask
        a=np.zeros(5)
        b=np.zeros(5)
        trace=[]
        for i in range(1,1201):
            k=rng.integers(0,len(y),128)
            z=x[k]
            winner=z[np.arange(len(k)),(z@w).argmax(1)]
            p=1/(1+np.exp(-(winner@w)))
            grad=winner.T@(p-y[k])/len(k)
            a=.9*a+.1*grad
            b=.999*b+.001*grad**2
            w-=mask*.04*(a/(1-.9**i))/(np.sqrt(b/(1-.999**i))+1e-8)
            if i in (1,100,500,1200):
                trace.append(float(-np.log(np.where(y[k],p,1-p)).mean()))
        models[name]=w
        losses[name]=trace
    return models,losses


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
    print('Locked write decisions',len(result))
