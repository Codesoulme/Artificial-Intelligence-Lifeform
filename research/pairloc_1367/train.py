"""Learn per-address evidence from equality reports without a supplied evaluation address."""
from pathlib import Path
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from reader_1269.train import read,save,digest,archive,SEEDS
from itertools import combinations, product
MAIN='relation'
METHODS=(MAIN,'raw','hidden','vote','exact')
KEYS=list(product(range(4),range(4),range(4),range(2)))


def train():
    return dict(seeds=[3761670,4761670],steps=1600,count=4096,
                panels={'four':[5761674,4,5,320,False],'six':[5761676,6,9,320,False],
                        'eight':[5761678,8,12,320,False],'double':[6761670,6,9,320,True],
                        'live':[7761670,6,9,8,False]})


def examples(u,n,k,count,double):
    rng=np.random.default_rng(u)
    pairs=list(combinations(range(n),2))
    out=[]
    for i in range(count):
        old=rng.integers(4,size=n)
        now=(old+rng.integers(1,4,size=n))%4
        bad=rng.choice(n,2,replace=False).tolist() if double else ([int(rng.integers(n))] if i%5 else [])
        true=now.copy()
        true[bad]=old[bad]
        obs=[]
        for j in rng.choice(len(pairs),k,replace=False):
            a,b=pairs[j]
            obs.append([a,b,int(true[a]==true[b])])
        out.append(dict(old=old.tolist(),now=now.tolist(),obs=obs,bad=bad))
    return out


def codes(records,hidden=False):
    n=len(records[0]['now'])
    x=np.zeros((len(records),n,128))
    for row,r in enumerate(records):
        current=r['now']
        old=current if hidden else r['old']
        for a,b,y in r['obs']:
            for j,k in [(a,b),(b,a)]:
                x[row,j,32*old[j]+8*current[j]+2*current[k]+y]+=1
    return x


def features(mode):
    if mode==MAIN:
        return np.asarray([[int(a==c),int(b==c),y] for a,b,c,y in KEYS],float)
    return np.array([np.concatenate([np.eye(4)[a],np.eye(4)[b],np.eye(4)[c],np.eye(2)[y]])
                     for a,b,c,y in KEYS])


def forward(weights,x,design):
    w,b,v,d=weights
    h=np.tanh(design@w+b)
    z=np.zeros((len(x),x.shape[1]+1))
    z[:,:-1]=x@(h@v)+d[0]
    e=np.exp(z-z.max(1,keepdims=True))
    return e/e.sum(1,keepdims=True),h


def fit(cfg,u):
    records=examples(u,4,5,cfg['count'],False)
    x=codes(records)
    targets=np.array([r['bad'][0] if r['bad'] else 4 for r in records])
    result={}
    for mode in (MAIN,'raw'):
        design=features(mode)
        rng=np.random.default_rng(u+1)
        weights=[rng.normal(0,.25,(design.shape[1],24)),np.zeros(24),rng.normal(0,.25,24),np.zeros(1)]
        m=[np.zeros_like(w) for w in weights]
        v=[np.zeros_like(w) for w in weights]
        def loss():
            p=forward(weights,x,design)[0]
            return float(-np.log(p[np.arange(len(x)),targets]).mean())
        initial=loss()
        for step in range(1,cfg['steps']+1):
            ix=rng.integers(len(x),size=128)
            part=x[ix]
            prob,h=forward(weights,part,design)
            prob[np.arange(128),targets[ix]]-=1
            delta=prob[:,:-1]/128
            ds=delta.reshape(-1)@part.reshape(-1,128)
            dh=ds[:,None]*weights[2]*(1-h*h)
            gradients=(design.T@dh,dh.sum(0),h.T@ds,np.array([delta.sum()]))
            for j,g in enumerate(gradients):
                m[j]=.9*m[j]+.1*g
                v[j]=.999*v[j]+.001*g*g
                weights[j]-=.01*(m[j]/(1-.9**step))/(np.sqrt(v[j]/(1-.999**step))+1e-8)
        result[mode]=dict(initial=initial,final=loss(),weights=[w.tolist() for w in weights])
    return result


def decisions(net,records,mode):
    source=MAIN if mode=='hidden' else mode
    params=list(map(np.asarray,net[source]['weights']))
    p=forward(params,codes(records,mode=='hidden'),features(source))[0]
    return [dict(choice=int(y.argmax()) if y.max()>=.95 and y.argmax()<len(y)-1 else None,
                 prob=y.tolist()) for y in p]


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
