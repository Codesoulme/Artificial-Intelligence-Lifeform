"""Learn aggregate copying from overlap and distinguish it from provenance."""
from pathlib import Path
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from sources_1340.train import (read,save,digest,SEEDS,fingerprint,advance,learn)
MAIN='estimated'
CASES={'independent':0.,'partial':.5,'full':1.}
ARMS=('estimated','rate','origin','naive','equal')


def train():
    return dict(seed=761341,count=4096)


def tasks(fit):
    n=fit['count']
    rng=np.random.default_rng(fit['seed'])
    init=rng.integers(2,size=(n,3))
    active=np.concatenate([init[None],rng.random((12,n,3))<.04]).cumsum(0)%2
    ok=rng.random(active.shape)<np.where(active,.9,.2)
    y=rng.integers(6,size=n)
    orig=(y[:,None]+(~ok[-1])*rng.integers(1,6,size=(n,3)))%6
    select=rng.random(n)
    r=np.random.default_rng(fit['seed']+1)
    label=r.integers(6,size=n)
    offset=r.integers(1,6,size=(n,2))
    pair=(label[:,None]+(r.random((n,2))>=.55)*offset)%6
    gate=r.random(n)
    cases={}
    for name,val in CASES.items():
        echo=select<val
        reports=orig.copy()
        reports[echo,1]=orig[echo,0]
        sample=pair.copy()
        sample[gate<val,1]=pair[gate<val,0]
        cases[name]=(reports,echo,sample)
    return ok[:12].astype(int),y,cases


def estimate(theta,sample):
    mu=(theta[0]+theta[1])/2
    chance=mu**2+(1-mu)**2/5
    match=(sample[:,0]==sample[:,1]).mean()
    return float(np.clip((match-chance)/(1-chance),0,1))


def reliability(theta,z):
    return theta[1]+(theta[0]-theta[1])*np.asarray(z['local'])


def visible(x,after,method,r=0.,edge=None):
    keep=np.ones_like(x,dtype=bool)
    keep[:,0]=not after
    if method=='origin':
        keep[:,1]=~edge
    elif method=='equal':
        keep[:,1:]=x[:,1:]!=x[:,:1]
    elif method in ('estimated','rate') and after and r>.1:
        keep[:,1]=False
    return keep


def act(x,p,keep,r=0.):
    data=np.where(keep,x,-1)
    q=np.where(data[...,None]==np.arange(6),p[...,None],(1-p[...,None])/5)
    if r:
        assert keep.all()
        q[:,1]=(1-r)*q[:,1]+r*(data[:,0]==data[:,1])[:,None]
    mass=np.where(keep[...,None],q,1.).prod(1)
    prob=mass/mass.sum(1,keepdims=True)
    top=np.rint(1e7*prob.max(1)).astype(int)
    out=np.where(top>=7500000,prob.argmax(1),-1)
    mask=keep.astype(int)@np.array([1,2,4])
    return np.stack([out,top,mask],axis=1)


def run_case(x,p,m,after,rate,edge=None):
    keep=visible(x,after,m,rate,edge)
    return act(x,p,keep,rate if not after and m in ('estimated','rate') else 0.)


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
