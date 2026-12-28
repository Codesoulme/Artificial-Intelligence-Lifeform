"""Keyed state with evidence-weighted source sharing."""
from pathlib import Path
import time
import sys
from itertools import product
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from latent_1320.train import read,save,digest,SEEDS,stream,estimate,samples

from speed_1322.train import mixture,filter_all,decide

MAIN='select'
NAMES=(MAIN,'separate','shared','speed','flat')
CASES={'own':[0]*4,'echo':[1]*4,'pair':[0,1,0,1],'except':[1,1,1,0],'partial':[.2,.8,.6,.4]}


def train():
    return dict(seed=761323,batch=128,rounds=24,conditions=CASES)


def events():
    for i in range(24):
        for k in range(3):
            yield k,i,True
        if i==20:
            yield 3,2,False
        if i<3 or i>=21:
            yield 3,i if i<3 else i-18,True


def material(fit):
    rng=np.random.default_rng(fit['seed'])
    raw=rng.random((5,fit['rounds'],4,fit['batch']))
    a,b,_,y=stream(raw[:4],.08)
    for case,r in fit['conditions'].items():
        yield case,a,np.where(raw[4]<np.asarray(r)[None,:,None],a,b),y


def table(a,b,params):
    # One independent filter over each object's history, read only up to its visit count.
    entry,stay=params['enter'],params['stay']
    e=entry/(1-stay+entry)
    noise=np.array([[1-entry,entry],[1-stay,stay]])
    grid=list(product(params['rates'],[0.,.5,1.]))
    jump=np.array([np.kron([[1-p,p],[p,1-p]],np.kron(noise,noise)) for p,c in grid])
    y,u,v=np.asarray(list(product(range(2),repeat=3))).T
    copy=np.array([c for p,c in grid])[:,None,None]
    prior=.5*np.where(u,e,1-e)*np.where(v,e,1-e)
    dist=np.broadcast_to(prior,(len(grid),a.shape[1],8))/len(grid)
    hist=[]
    for i,(l,r) in enumerate(zip(a,b)):
        if i:
            dist=dist@jump
        own=(r[:,None]==(y^v))
        ok=(l[:,None]==(y^u))
        dist=dist*ok*(copy*(l==r)[:,None]+(1-copy)*own)
        dist/=dist.sum(axis=(0,2),keepdims=True)
        z=dist.reshape(-1,3,len(l),8).sum(0)
        hist.append((z.sum(2).T,z[:,:,4:].sum(2).T))
    return hist


def combine(records,k):
    mass,positive=records[k]
    local=positive.sum(1)
    others=np.prod([3*v[0] for j,v in records.items() if j!=k],axis=0)
    odds=(mass*others).sum(1)
    numerator=(positive*others).sum(1)
    return (numerator+local)/(1+odds),local,numerator/odds,odds/(1+odds)


def keyed(a,b,params,aliases):
    n=a.shape[-1]
    bank={aliases[k]:table(a[:6 if k==3 else 24,k],b[:6 if k==3 else 24,k],params) for k in range(4)}
    records={name:(np.full((n,3),1/3),np.full((n,3),1/6)) for name in sorted(aliases)}
    out=[]
    for k,i,write in events():
        name=aliases[k]
        if write:
            records[name]=bank[name][i]
        out.append(combine(records,name))
    return np.stack(out,axis=1)


def predict(a,b,params):
    pred=keyed(a,b,params,[0,1,2,3])
    assert np.allclose(pred,keyed(a,b,params,[2,3,0,1]),rtol=0,atol=1e-13)
    result=dict(zip(NAMES[:3],pred[:3]))
    single=[mixture(a[:6 if k==3 else 24,k],b[:6 if k==3 else 24,k],params)[0]['adaptive'] for k in range(4)]
    result['speed']=np.stack([single[k][i] for k,i,_ in events()])
    x,z=[np.stack([src[i,k] for k,i,w in events() if w]) for src in (a,b)]
    flat=mixture(x,z,params)[0]['adaptive']
    result['flat']=flat[np.cumsum([w for k,i,w in events()])-1]
    return result,pred[3]


def targets(a,b,y,copies):
    gold=[]
    ref=[]
    for k,c in enumerate(copies):
        p,_=filter_all(a[:,k],b[:,k],dict(rates=[.08],enter=.08,stay=.5),0.,[c]*len(a))
        ref.append(p)
    for k,i,_ in events():
        gold.append(y[i,k])
    return np.stack(gold),np.stack([ref[k][i] for k,i,_ in events()])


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
