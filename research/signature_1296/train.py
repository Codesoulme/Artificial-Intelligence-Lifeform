"""Learn signatures on historical responses, then transfer only within a signature."""
from pathlib import Path
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from induction_1295.train import SEEDS,read,save,digest,teacher,learn,features,ask as oldask,decide as olddecide

MAIN='live'


def encode(d,r):
    if d:
        return features(d,r,'raw')
    grid=np.array(r)
    delta=np.zeros((7,7))
    dots=np.argwhere(grid>0)
    for a in dots:
        for b in dots:
            delta[tuple(a-b+3)]+=1
    return np.append(delta.ravel(),grid.sum()/4)


def train():
    root=ROOT.parent/'induction_1295/results'
    assert digest(root/'fit.json')==read(root/'records.json')['fit.json']
    prior=read(root/'fit.json')
    models=[]
    for d,m in enumerate(prior['models']):
        rows=[x for case in prior['cases'][2*d:2*d+2] for x in [case['support']]+case['pool']+case['test']]
        x=np.stack([encode(d,r) for r in m['objects']])
        test=np.stack([encode(d,r) for r in rows])
        y=np.array(m['answers'])
        apply=learn(x,y,d)
        models.append(dict(logits=apply(test).tolist(),errors=((apply(x)>0)!=y).sum(0).tolist(),
                           raw=m['raw']['logits']))
    return dict(cases=prior['cases'],models=models)


def views(fit,c,kind):
    start=17*(c%2)
    rows=fit['models'][c//2][kind][start:start+17]
    return (np.array(rows)>0).astype(int).tolist()


def ask(matrix,hist):
    seen=[matrix[0]]+[matrix[q+1] for q,_ in hist]
    def novelty(i):
        return min(sum(a!=b for a,b in zip(matrix[i+1],r)) for r in seen)
    q=max(range(4),key=novelty)
    return q if novelty(q) else None


def decide(matrix,hist,i):
    pairs=[(matrix[0],1)]+[(matrix[q+1],b) for q,b in hist]
    actions={b for x,b in pairs if x==matrix[i+5]}
    return actions.pop() if len(actions)==1 else None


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
