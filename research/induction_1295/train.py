"""Fit four response columns from synthetic histories. No network parameters are exported."""
from pathlib import Path
from itertools import product,combinations
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from contrasts_1294.train import SEEDS,read,save,digest,sense

MAIN='live'


def teacher(d,r):
    a,b=sense(d,r)
    return [a*b,a,b,1,a|b,int(a==b),int(a<=b),int(b<=a)]


def history(d):
    if not d:
        for line,(u,v),color,flip in product(range(4),combinations(range(4),2),range(1,5),range(2)):
            x=np.zeros((4,4),int)
            x[line,[u,v]]=color
            yield (x if not flip else x.T).tolist()
    else:
        for i,(end,peak,l,r) in enumerate(product((-3,-2,-1,1,2,3),(-4,-2,1,3,5),(-5,-4),(-6,-3))):
            t=100+7*i
            yield [t,t+l,t+peak,t+r,t+end]


def features(d,r,kind):
    if kind=='given':
        return np.array(sense(d,r),float)*2-1
    x=np.ravel(np.asarray(r,float))
    return (x-x.mean())/5 if d else x/4


def bias(x):
    return np.column_stack([x,np.ones(len(x))])


def learn(x,y,d):
    rand=np.random.default_rng(3495+d)
    x=bias(x)
    a=rand.normal(0,.3,(x.shape[1],32))
    b=rand.normal(0,.2,(33,4))
    for _ in range(1200):
        h=bias(np.tanh(x@a))
        err=(1/(1+np.exp(-h@b))-y)/len(y)
        grad=(err@b[:-1].T)*(1-h[:,:-1]**2)
        a-=.35*(x.T@grad)
        b-=.35*(h.T@err)
    return lambda z:bias(np.tanh(bias(z)@a))@b


def train():
    root=ROOT.parent/'contrasts_1294/results'
    assert digest(root/'fit.json')==read(root/'records.json')['fit.json']
    cases=read(root/'fit.json')
    models=[]
    for d in range(2):
        rows=[r for case in cases[2*d:2*d+2] for r in [case['support']]+case['pool']+case['test']]
        trainset=[x for x in history(d) if x not in rows]
        y=np.array([teacher(d,x)[:4] for x in trainset])
        model=dict(objects=trainset,answers=y.tolist())
        for kind in ('raw','given'):
            x=np.array([features(d,r,kind) for r in trainset])
            test=np.array([features(d,r,kind) for r in rows])
            apply=learn(x,y,d)
            model[kind]=dict(logits=apply(test).tolist(),errors=((apply(x)>0)!=y).sum(0).tolist())
        models.append(model)
    return dict(cases=cases,models=models)


def views(fit,c,kind):
    scores=fit['models'][c//2][kind]['logits']
    return (np.array(scores[17*(c%2):17*(c%2+1)])>0).astype(int).tolist()


def keep(matrix,hist):
    return [k for k,v in enumerate(matrix[0]) if v and all(matrix[q+1][k]==a for q,a in hist)]


def ask(matrix,hist):
    remaining=keep(matrix,hist)
    def split(i):
        a=sum(matrix[i+1][k] for k in remaining)
        return min(a,len(remaining)-a)
    q=max(range(4),key=split)
    return q if split(q) else None


def decide(matrix,hist,i):
    p={matrix[i+5][k] for k in keep(matrix,hist)}
    return p.pop() if len(p)==1 else None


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
