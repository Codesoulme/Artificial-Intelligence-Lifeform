"""Infer a pair's propensity to repeat another report from past co-answers."""
from pathlib import Path
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from recheck_1343.train import (read,save,digest,SEEDS,fingerprint,histories,probabilities,
                                reports,rounded,fit_model,rank)
MAIN='posterior'
CASES={'cold':(0,0),'few':(12,15),'fresh':(12,24),'old':(0,12),'recent':(0,15),'long':(0,24)}
ARMS=(MAIN,'naive','single','pool','rate','flag')


def train():
    return dict(seeds=[2761443,2761444],widths=[6,8],count=8192)


def joint(seed,n,k,training=False):
    rng=np.random.default_rng(seed)
    strong=rng.integers(2,size=n).astype(bool)
    r=np.where(strong,.9,.02)
    if training:
        rates=np.broadcast_to(r,(12,n))
    else:
        rates=np.where(np.arange(24)[:,None]<12,np.where(strong,.02,.9),r)
    yes=rng.random(rates.shape)<.55
    chance=np.where(yes,.55,.45/(k-1))
    natural=rng.random(rates.shape)<chance
    same=natural|(rng.random(rates.shape)<rates)
    return yes,same,r,rng.random(n)<r


def moments(seed,mu):
    yes,same,_,_=joint(seed+1300000,8192,6,True)
    q=np.where(yes,mu,(1-mu)/5)
    z=(same-q)/(1-q)
    a=z.sum(0)
    b=(z*z).sum(0)
    c=(z**3).sum(0)
    m1=float(a.mean()/12)
    m2=float((a*a-b).mean()/132)
    m3=float((a**3-3*a*b+2*c).mean()/1320)
    scale=(m3-m1*m2)/(m2-m1**2)
    product=scale*m1-m2
    distance=(scale**2-4*product)**.5
    l,h=np.clip([(scale-distance)/2,(scale+distance)/2],.001,.999)
    frac=float(np.clip((m1-l)/(h-l),.01,.99))
    assert .001<=l<h<=.999
    return dict(l=float(l),h=float(h),frac=frac,mu=mu,moments=[m1,m2,m3])


def update(model,k,yes,same,p=None):
    z=model
    if p is None:
        p=np.tile([1-z['frac'],z['frac']],(yes.shape[1],1))
    for correct,match in zip(yes,same):
        q=np.where(correct,z['mu'],(1-z['mu'])/(k-1))
        low=z['l']+(1-z['l'])*q
        high=z['h']+(1-z['h'])*q
        a=p[:,1]*np.where(match,high,1-high)
        b=p[:,0]*np.where(match,low,1-low)
        p=np.column_stack([b,a])/(a+b)[:,None]
    return p


def prepare(seed):
    saved=read(ROOT.parent/'recheck_1343'/'results'/f'{seed}.json.gz')['model']
    assert saved==fit_model(seed)
    return saved,moments(seed,sum(saved['theta'][:2])/2)


def choose(model,k,u,n):
    p=probabilities(histories(u,n)[0],model['theta'])
    idx=rank(p,k,model)['learned']
    return p,idx


def decide(vals,p,k,rate):
    lik=np.where(vals[...,None]==np.arange(k),p[...,None],(1-p[...,None])/(k-1))
    repeated=(vals[:,1]==vals[:,2])[:,None]
    lik[:,2]=(1-rate[:,None])*lik[:,2]+rate[:,None]*repeated
    mass=lik.prod(1)
    assert np.all(mass.sum(1)>0)
    top=rounded(mass.max(1)/mass.sum(1))
    return np.column_stack([np.where(top>=7500000,mass.argmax(1),-1),top])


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
