"""Response matching from graph messages shared across source positions."""
from pathlib import Path
import random
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from multiplicity_1304.train import (read,save,SEEDS,digest,objects,source,matrix,fit_model as fit_prior)

MAIN='relative'
MODELS=('edge','node',MAIN)
METHODS=MODELS+('degree','table')


def train():
    tasks=source('multiplicity_1304')
    for w,seq in tasks.items():
        for t in seq:
            t['codes']=objects(int(w))
    rng=random.Random(61305)
    fresh=[]
    for _ in range(16):
        codes=[]
        novel=[]
        for k in range(1,6):
            group=rng.sample([x for x in range(1024) if x.bit_count()==k],10)
            codes.extend(group[:8])
            novel.extend(group[8:])
        p=rng.sample(range(10),10)
        maps=[p.copy()]
        for i in rng.sample(range(10),2):
            z=maps[-1].copy()
            z[i]=(z[i]+rng.randrange(1,10))%10
            maps.append(z)
        mem=[rng.randrange(2) for x in codes]
        mixed=mem.copy()
        for i,j in enumerate(rng.sample(range(40),20)):
            mixed[j]=-1 if i<10 else -2
        queries=[sum(1<<p.index(j) for j in range(10) if x>>j&1) for x in codes+novel]
        rng.shuffle(queries)
        fresh.append(dict(p=p,maps=maps,codes=codes,mem=mem,mixed=mixed,order=[queries]))
    tasks['10']=fresh
    return tasks


def graph(q,p,codes,method):
    # Four trainable vectors. The row stores just their linear coefficients.
    w=len(p)
    x=(np.asarray(q)[:,None]>>np.arange(w))&1
    s=(np.asarray(codes)[:,None]>>np.arange(w))&1
    routes=np.eye(w,dtype=int)[p]
    if method=='edge':
        routes=np.eye(w,dtype=int)
        s=s[:,p]
    shape=(len(x),len(s),w)
    expand=lambda a:np.broadcast_to(a,shape)
    data=np.stack([expand(((1-x)@routes)[:,None,:]),expand((x@routes)[:,None,:]),
                   expand(1-s),expand(s)],axis=3)
    return data.reshape(-1,w,4)


def compress(rows,method):
    # Local preactivations are evaluated once per distinct input.
    batch,w,_=rows.shape
    flat=rows.reshape(-1,4)
    code=(flat[:,0]*(w+1)+flat[:,1])*2+flat[:,3]
    keys,idx=np.unique(code,return_index=True)
    z=flat[idx].astype(float)
    index=np.searchsorted(keys,code)
    freq=np.zeros((batch,len(keys)),float)
    np.add.at(freq,(np.repeat(np.arange(batch),w),index),1.)
    if method=='relative':
        bias=np.array([[1,0,1,0],[0,1,0,1]],float)
        freq=np.column_stack([freq,-freq@z[:,2:]])
        z=np.vstack([z,bias])
    return freq,z


def examples(method):
    ps=[list(range(4))]
    for i in range(4):
        for j in range(4):
            if i!=j:
                r=ps[0].copy()
                r[i]=j
                ps.append(r)
    raw=np.concatenate([graph(range(16),p,range(16),method) for p in ps])
    freq,z=compress(raw,method)
    y=np.tile(np.eye(16).ravel(),13)
    keys,ix,n=np.unique(freq,axis=0,return_inverse=True,return_counts=True)
    targets=np.bincount(ix.ravel(),weights=y)/n
    return keys,z,targets,n/n.sum()


def forward(f,z,weights):
    a,b,c=weights
    h=np.tanh(z@a)
    u=f@h
    r=np.tanh(u@b[:-1]+b[-1])
    logits=r@c[:-1]+c[-1]
    return logits,(h,u,r)


def step(data,weights):
    f,z,y,mass=data
    logits,(h,u,r)=forward(f,z,weights)
    a,b,c=weights
    e=(1/(1+np.exp(-logits))-y)*mass
    dc=np.r_[r.T@e,e.sum()]
    g=e[:,None]*c[:-1]*(1-r*r)
    db=np.vstack([u.T@g,g.sum(0)])
    da=z.T@((f.T@(g@b[:-1].T))*(1-h*h))
    return float(mass@(np.logaddexp(0,logits)-y*logits)),[da,db,dc]


def check_grad(data,weights):
    _,grad=step(data,weights)
    errors=[]
    for w,g in zip(weights,grad):
        k=np.unravel_index(abs(g).argmax(),g.shape)
        v=w[k]
        w[k]=v+1e-5
        hi=step(data,weights)[0]
        w[k]=v-1e-5
        lo=step(data,weights)[0]
        w[k]=v
        errors.append(float(abs((hi-lo)/2e-5-g[k])))
    assert max(errors)<1e-6
    return errors


def fit_model(seed):
    prior,_=fit_prior(seed)
    params={k:prior[k] for k in ('degree','table')}
    trace={}
    for method in MODELS:
        rng=np.random.default_rng(seed)
        weights=[rng.normal(0,.2,shape) for shape in [(4,16),(17,24),(25,)]]
        data=examples(method)
        losses=[]
        errors=check_grad(data,weights)
        avg=[np.zeros_like(v) for v in weights]
        sq=[np.zeros_like(v) for v in weights]
        for i in range(1,1601):
            loss,grad=step(data,weights)
            for j,g in enumerate(grad):
                avg[j]=.9*avg[j]+.1*g
                sq[j]=.999*sq[j]+.001*g*g
                weights[j]-=.015*(avg[j]/(1-.9**i))/(np.sqrt(sq[j]/(1-.999**i))+1e-8)
            if i in (1,200,1600):
                losses.append(loss)
        trace[method]=dict(loss=losses,gradient=errors)
        params[method]=weights
    return params,trace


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
