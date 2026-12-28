"""Budgeted individual source verification with no label input to ordering."""
from pathlib import Path
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from provenance_1341.train import (read,save,digest,SEEDS,fingerprint,advance,
                                   learn,estimate,reliability,act)
MAIN='joint'
CASES={'low':.2,'mid':.5,'high':.8}
BUDGETS=(0,1,2,4)
ARMS=(MAIN,'preserve','value','order')


def train():
    return dict(seed=761342,count=4096)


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


def gain(a,b,c):
    chance=a*b+(1-a)*(1-b)/5
    corrected=a*b/chance
    before=np.where(np.rint(c*1e7)>=7500000,4*(1-c),1.)
    equal=b*c+(1-b)*(1-c)/5
    equal_mass=corrected*c+(1-corrected)*(1-c)/5
    take=np.rint(1e7*b*c/equal)>=7500000
    loss1=np.where(take,4*(equal_mass-corrected*c),equal_mass)
    best=np.maximum(b*(1-c),(1-b)*c)
    take=np.rint(1e7*best/(1-equal))>=7500000
    hit=np.where(b>c,corrected*(1-c),(1-corrected)*c)
    loss2=np.where(take,4*(1-equal_mass-hit),1-equal_mass)
    return chance,before-loss1-loss2


def priority(p,same,r):
    chance,value=gain(*p.T)
    prob=(1-r)*chance/(r+(1-r)*chance)
    scores=dict(joint=prob*(value+.25),preserve=prob,value=prob*value,order=np.zeros(len(p)))
    ids=np.flatnonzero(same)
    return {m:ids[np.argsort(-np.rint(v[ids]*1e8),kind='stable')].tolist() for m,v in scores.items()}


def verify(x,p,same,idx,replies):
    assert len(idx)==len(set(idx))==len(replies)
    mask=np.zeros_like(x,dtype=bool)
    mask[:,2]=True
    mask[:,1]=~same
    mask[idx,1]=~np.asarray(replies,dtype=bool)
    safe=np.where(mask,x,-1)
    result=act(safe,p,mask)
    assert np.array_equal(result,act(np.where(mask,x,(x+2)%6),p,mask))
    return result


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
