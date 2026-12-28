"""Paired collision tasks for a reversible example learner."""
from itertools import product
from pathlib import Path
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from labels_1327.train import (read,save,digest,SEEDS,fingerprint,Evidence,
                               gradient,fit_model as original)

MAIN='mixed'
CASES=('unique','merged','override','duplicate','broken')
STAGES=('bad','clean','remove')


def train():
    return dict(seed=761328,count=48,n=16,q=24)


def tasks(fit):
    rng=np.random.default_rng(fit['seed'])
    grid=list(product(range(3),repeat=5))
    n=fit['n']
    for i in range(fit['count']):
        a,b,c,e,_=rng.permutation(5)
        vocab=rng.permutation(1000)
        table=rng.integers(6,size=27)
        base=[grid[k] for k in rng.permutation(len(grid))[:n+fit['q']]]
        decoy=rng.integers(3,size=fit['q'])
        for case in CASES:
            xs,ys,keys,flags=[],[],[],[]
            for j,x in enumerate(base):
                p=x[a]+3*x[b]+9*x[c]
                flip=case=='override' and x[a]==x[e]==0
                offset=p if case=='unique' else (table[p]+flip)%6
                u=int(decoy[j-n]) if case=='broken' and j>=n else x[a]
                xs.append(x+(u,) if case in ('duplicate','broken') else x)
                ys.append(int(vocab[offset]))
                keys.append((p,flip))
                flags.append(flip or u!=x[a])
            yield f'{case}/{i}',list(zip(xs[:n],ys[:n])),xs[n:],ys[n:],keys,flags[n:]


def sample_rows(rng,mixed):
    grid=np.array(list(product(range(3),repeat=5)))
    x=grid[rng.random((96,243)).argsort(axis=1)[:,:17]]
    order=rng.random((96,5)).argsort(axis=1)
    width=rng.integers(1,4,size=(96,1))
    z=np.take_along_axis(x,order[:,None,:],axis=2)
    codes=z[:,:,0]+3*(width>=2)*z[:,:,1]+9*(width>=3)*z[:,:,2]
    table=rng.integers(6,size=(96,27))
    use=rng.integers(2,size=(96,1)).astype(bool)
    vocab=rng.random((96,27)).argsort(axis=1)
    idx=np.where(use & mixed,np.take_along_axis(table,codes,axis=1),codes)
    return x,np.take_along_axis(vocab,idx,axis=1)


def batch(rng,mixed):
    x,y=sample_rows(rng,mixed)
    i,j=np.triu_indices(16,1)
    a=x[:,i]==x[:,j]
    b=(y[:,i]==y[:,j])[:,:,None]
    counts=np.stack([(a&b).sum(1),(a&~b).sum(1),(~a&b).sum(1),(~a&~b).sum(1)],axis=-1)
    match=y[:,:16]==y[:,16:]
    return np.log1p(counts.astype(float)),(x[:,:16]!=x[:,16:]).astype(float),np.column_stack([match,~match.any(1)])


def optimize(seed,mixed):
    rng=np.random.default_rng(seed)
    params=[rng.normal(0,.2,(5,12)),rng.normal(0,.2,12),np.zeros(1)]
    avg=[np.zeros_like(x) for x in params]
    sq=[np.zeros_like(x) for x in params]
    trace=dict(loss=[],gradient=[])
    for i in range(1,801):
        sample=batch(rng,mixed)
        loss,grads=gradient(params,*sample)
        if i in (1,200,400,800):
            trace['loss'].append(loss)
        for j,(x,g) in enumerate(zip(params,grads)):
            if i==1:
                idx=np.unravel_index(abs(g).argmax(),g.shape)
                old=x[idx]
                x[idx]=old+1e-5
                hi=gradient(params,*sample)[0]
                x[idx]=old-1e-5
                lo=gradient(params,*sample)[0]
                x[idx]=old
                trace['gradient'].append(abs(float(g[idx])-(hi-lo)/2e-5))
        for j,(x,g) in enumerate(zip(params,grads)):
            avg[j]=.9*avg[j]+.1*g
            sq[j]=.999*sq[j]+.001*g*g
            x-=.02*(avg[j]/(1-.9**i))/(np.sqrt(sq[j]/(1-.999**i))+1e-8)
    assert max(trace['gradient'])<1e-6
    return params,trace


def fit_model(seed):
    models=dict(original=original(seed),wide=optimize(seed,False),mixed=optimize(seed,True))
    return {k:v[0] for k,v in models.items()},{k:v[1] for k,v in models.items()}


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
