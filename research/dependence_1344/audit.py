"""Enumerated training moments and scalar posterior replay on identical reports."""
from pathlib import Path
from itertools import combinations
import sys
import math
import numpy as np
from train import ROOT,read,fingerprint


def scalar(bits,t):
    high,low,rate=t
    a=b=.5
    for ok in bits:
        a*=high if ok else 1-high
        b*=low if ok else 1-low
        a,b=(1-rate)*a+rate*b,rate*a+(1-rate)*b
    return (high*a+low*b)/(a+b)


def generate(seed,k,theta):
    rng=np.random.default_rng(seed)
    n=8192
    state=rng.integers(2,size=(n,3))
    history=[]
    for _ in range(12):
        history.append(rng.random((n,3))<np.where(state,.9,.2))
        state=(state+(rng.random((n,3))<.04))%2
    y=rng.integers(k,size=n).tolist()
    correct=rng.random((n,3))<np.where(state,.9,.2)
    shifts=rng.integers(1,k,size=(n,3))
    echo=rng.random(n)<.5
    p=[[scalar([v[i,j] for v in history],theta) for j in range(3)] for i in range(n)]
    reports=[[z if correct[i,j] else (z+int(shifts[i,j]))%k for j in range(3)] for i,z in enumerate(y)]
    return p,y,reports,echo



def pairs(seed,k,length):
    rng=np.random.default_rng(seed)
    high=rng.integers(2,size=8192).astype(bool)
    yes=rng.random((length,8192))<.55
    match=rng.random((length,8192))<np.where(yes,.55,.45/(k-1))
    for t in range(length):
        state=~high if length==24 and t<12 else high
        match[t]|=rng.random(8192)<np.where(state,.90,.02)
    rate=np.where(high,.9,.02)
    return yes,match,rate,rng.random(8192)<rate


def verify_model(seed,policy,model):
    mu=sum(policy['theta'][:2])/2
    yes,same,_,_=pairs(seed+1300000,6,12)
    q=np.where(yes,mu,(1-mu)/5)
    z=np.where(same,1.,-q/(1-q))
    a,b,c=[float(np.mean([z[list(idx)].prod(axis=0).mean() for idx in combinations(range(12),d)]))
           for d in (1,2,3)]
    coef=np.linalg.solve([[a,-1],[b,-a]],[b,c])
    lo,hi=sorted(np.clip(np.roots([1.,-coef[0],coef[1]]),.001,.999))
    frac=max(.01,min(.99,(a-lo)/(hi-lo)))
    assert max(abs(u-v) for u,v in zip([a,b,c,lo,hi,frac,mu],
          model['moments']+[model['l'],model['h'],model['frac'],model['mu']]))<1e-11


def posterior(z,k,history):
    l,h=z['l'],z['h']
    a,b=1-z['frac'],z['frac']
    for ok,same in history:
        q=z['mu'] if ok else (1-z['mu'])/(k-1)
        a*=l+(1-l)*q if same else (1-l)*(1-q)
        b*=h+(1-h)*q if same else (1-h)*(1-q)
    return (a*l+b*h)/(a+b),b/(a+b)


def decision(v,p,k,r):
    def likely(j,y):
        return p[j] if v[j]==y else (1-p[j])/(k-1)
    weights=[likely(0,y)*likely(1,y)*((1-r)*likely(2,y)+r*int(v[2]==v[1])) for y in range(k)]
    top=max(weights)
    prob=top/sum(weights)
    return weights.index(top) if round(prob*1e7)>=7500000 else -1,prob


def audit(root):
    assert read(root/'fit.json')==dict(seeds=[2761443,2761444],widths=[6,8],count=8192)
    rows=read(root/'decisions.json.gz')
    assert len(rows)==4
    checks={}
    groups={}
    for seed in ('282000','283000'):
        raw=read(root/(seed+'.json.gz'))
        policy=read(ROOT.parent/'recheck_1343'/'results'/(seed+'.json.gz'))['model']
        assert policy==raw['policy']
        model=raw['model']
        verify_model(int(seed),policy,model)
        for k,u in ((6,2761443),(8,2761444)):
            key=seed+'/'+str(k)
            rec=rows[key]
            p,y,obs,_=generate(u,k,policy['theta'])
            yes,match,rates,copy=pairs(u+100000,k,24)
            order=[]
            errors=0
            for i,(a,b,c) in enumerate(p):
                if round(a*1e7)<7500000:
                    continue
                errors+=int(y[i]!=obs[i][0])
                x,l,h=1-a,min(b,c),max(b,c)
                f=[1,x,l,h,l*h,x*l,x*h,x*l*h,l*l,h*h,x*x]
                score=math.fsum(q*w for q,w in zip(f,policy['coef']))
                order.append((-round(score*1e7),i))
            idx=[i for _,i in sorted(order)[:len(order)//4]]
            saved=raw['records'][str(k)]
            assert fingerprint(saved['body'])==saved['checksum'] and saved['body']['idx']==idx
            g=groups[key]=dict(n=len(order),asked=len(idx),prior=errors,found=0,copied=0,tests={})
            assert rec['n']==g['n'] and rec['prior']==errors and len(rec['y'])==len(idx)
            tests=g['tests']
            for j,i in enumerate(idx):
                hist=list(zip(yes[:,i],match[:,i]))
                flag=bool(copy[i])
                v=obs[i].copy()
                if flag:
                    v[2]=v[1]
                assert rec['y'][j]==y[i] and rec['flag'][j]==int(flag) and rec['obs'][j]==v
                g['copied']+=int(flag)
                bad=v[0]!=y[i]
                g['found']+=int(bad)
                state=saved['body']['old'][j]
                assert abs(sum(state)-1)<1e-14
                assert abs(posterior(model,k,hist[:12])[1]-state[1])<1e-11
                values=dict(naive=0.,single=1.,pool=posterior(model,k,[])[0],rate=rates[i],flag=float(flag))
                for name,data in zip(('cold','few','fresh','old','recent','long'),
                                 ([],hist[12:15],hist[12:],hist[:12],hist[:15],hist)):
                    values[name]=posterior(model,k,data)[0]
                for name,rate in values.items():
                    data=rec['methods'][name]
                    act,pr=decision(v if name!='single' else [v[0],v[1],v[1]],p[i],k,rate)
                    answer,prob=data['results'][j]
                    forecast=data['forecast'][j]
                    assert answer==act and abs(pr-prob/1e7)<5.001e-8 and abs(rate-forecast/1e7)<5.001e-8
                    t=tests.setdefault(name,dict(repair=0,damage=0,net=0,cost=4*errors,lost=0,withdraw=0,squared=0))
                    t['squared']+=(forecast-10000000*int(flag))**2
                    t['cost']+=(1 if act<0 else 4*int(act!=y[i]))-4*int(bad)
                    if act<0:
                        t['withdraw' if bad else 'lost']+=1
                    elif bad and act==y[i]:
                        t['repair']+=1
                        t['net']+=1
                    elif not bad and act!=y[i]:
                        t['damage']+=1
                        t['net']-=1
            checks[key+'/cold']=rec['methods']['pool']==rec['methods']['cold']
            for name in ('fresh','long'):
                tag=key+'/'+name
                s=tests[name]
                checks[tag+'/net']=all(s['net']>tests[m]['net'] for m in ('pool','single'))
                checks[tag+'/rate']=s['net']>=.8*tests['rate']['net']
                checks[tag+'/harm']=s['damage']<=tests['naive']['damage']/2
                checks[tag+'/cost']=s['cost']<4*errors and s['cost']<tests['naive']['cost']
                checks[tag+'/mse']=s['squared']<tests['pool']['squared']
            checks[key+'/recovery']=tests['long']['net']>=.8*tests['fresh']['net']
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Verified enumerated moments, invisible flags, histories and decision accounting.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
