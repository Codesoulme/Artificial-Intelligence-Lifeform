"""Learn transition bits from active short-instruction demonstrations."""
from pathlib import Path
from itertools import product
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from ordered_1352.train import SEEDS,read,save,digest,select,predictions
from reader_1269.train import archive
MAIN='full'
MODES=('full','list','answers')
ITEMS=[dict(start=a,ops=list(w)) for n in (2,3) for a in (0,1) for w in product(range(3),repeat=n)]
BITS=np.array([[(p>>i)&1 for i in range(6)] for p in range(64)])


def train():
    seen=[p for p in range(64) if len({(p>>i)&3 for i in (0,2,4)})<3]
    return dict(seen=seen,seeds=[3761530,4761530],epochs=800,pools=64)


def features(qs,bits,m):
    x=np.zeros((len(qs),144))
    index=np.arange(len(qs))[:,None]
    if m=='answers':
        x[:,:6]=2*bits-1
    else:
        x[index,qs]=1
        if m=='full':
            x[index,qs+72]=2*bits-1
    return x


def generate(u,cfg):
    rng=np.random.default_rng(u)
    matrix=predictions(ITEMS)
    inputs=[]
    for _ in range(cfg['pools']):
        order=rng.permutation(72)
        pool=matrix[order]
        for p in cfg['seen']:
            ids=[]
            for _ in range(6):
                ids.append(select(pool,ids,pool[ids,p]))
            inputs.append(order[ids])
    qs=np.array(inputs)
    people=np.tile(cfg['seen'],cfg['pools'])
    return qs,matrix[qs,people[:,None]],BITS[people]


def fitnet(x,y,u,steps):
    rng=np.random.default_rng(u+1)
    weights=[rng.normal(0,.1,(144,48)),np.zeros(48),rng.normal(0,.1,(48,6)),np.zeros(6)]
    m=[np.zeros_like(w) for w in weights]
    v=[np.zeros_like(w) for w in weights]
    for t in range(1,steps+1):
        ix=rng.integers(0,len(x),size=128)
        a=x[ix]
        w,b,h,c=weights
        z=np.tanh(a@w+b)
        d=(1/(1+np.exp(-(z@h+c)))-y[ix])/len(ix)
        e=(d@h.T)*(1-z*z)
        for j,g in enumerate((a.T@e,e.sum(0),z.T@d,d.sum(0))):
            m[j]=.9*m[j]+.1*g
            v[j]=.999*v[j]+.001*g*g
            weights[j]-=.005*(m[j]/(1-.9**t))/(np.sqrt(v[j]/(1-.999**t))+1e-8)
    return weights


def logits(weights,x):
    w,b,h,c=weights
    return np.tanh(x@w+b)@h+c


def records(seed):
    cfg=archive('ordered_1352','fit.json')[seed]
    history=archive('ordered_1352','decisions.json.gz')[seed]
    raw=archive('ordered_1352',seed+'.json.gz')
    lookup={(v['start'],tuple(v['ops'])):i for i,v in enumerate(ITEMS)}
    pool=[lookup[v['start'],tuple(v['ops'])] for v in cfg['pool']]
    qs=np.array([[pool[q] for q in a['ids']] for a in history['pop']])
    bits=predictions(ITEMS)[qs,np.arange(64)[:,None]]
    actual=np.array([np.array(a['score'])[:6].sum(1).argmax(1) for a in raw['steps'][7]['reads']])
    return cfg,qs,bits,actual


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
