"""Clamp locally forced transition values while retaining a learned message update."""
from pathlib import Path
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from longread_1359.train import (SEEDS,read,save,digest,archive,predict,tensors,local,teacher,
                                 FIXED,matrix,pool,fresh,reuse,SOURCES)
from factorlearn_1358.train import logistic,forecast
from pathjoins_1355.train import sticky
MAIN='inside'
PROBS=('trained','project',MAIN,'fixed','local')
ARMS=PROBS+('veto','force','joint','certain')


def train():
    return dict(test=7761600,lengths=list(range(12,28)),sizes=[3,5],regression=[12,13,21,23])


def sampling(size,cfg):
    rng=np.random.default_rng(cfg['test']+size)
    if size==3:
        people=[i for i in range(64) if len({i%4,i//4%4,i//16})==3]*4
    else:
        prev={p for p,_ in fresh(5,archive('longread_1359','fit.json'))}
        assert len(prev)==96
        people=rng.choice(sorted(set(range(1024))-prev),96,replace=False).tolist()
    for p in people:
        ids=rng.choice(len(pool(size)),25 if size==3 else 49,replace=False)
        tests=[dict(start=int(rng.integers(2)),ops=rng.integers(size,size=n).tolist())
               for n in cfg['lengths']]
        yield p,ids[:1].tolist(),ids[1:].reshape(-1,8).tolist(),tests


def clamped(h,params,lock,values):
    prev=np.zeros_like(h[:,:,0,:])
    for t in range(4):
        p=np.where(lock,values,logistic(prev.sum(1,keepdims=True)-prev))
        x=1-.5*abs(h)+h*(p[...,None,:]-.5)
        # Prefix and suffix products avoid division by a forced zero.
        left=np.ones_like(x)
        right=np.ones_like(x)
        left[...,1:]=np.cumprod(x[...,:-1],axis=-1)
        right[...,:-1]=np.cumprod(x[...,:0:-1],axis=-1)[...,::-1]
        partial=left*right*np.any(h,axis=-1,keepdims=True)
        a=(partial*(h>=0)).sum(2)+.01
        b=(partial*(h<=0)).sum(2)+.01
        prev=params[t]*np.log(a/b)+(params[t+3]*prev if t else 0.)
    return np.where(lock,values,logistic(prev.sum(1)[0]))


def infer(h,params,base):
    values=np.array(list(map(np.mean,base)))
    lock=values!=.5
    raw=predict(params,h,np.eye(len(base))[None,:,None,:])[0]
    return np.stack([raw,np.where(lock,values,raw),clamped(h,params,lock,values),
                     clamped(h,FIXED,lock,values),values])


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
