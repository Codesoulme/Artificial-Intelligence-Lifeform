"""Scalar evaluation without using the vectorized acquisition or scoring rules."""
from pathlib import Path
import sys
import math
import numpy as np
from train import ROOT,read,learn,samples,fingerprint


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


def decide(k,values,p):
    masses=[math.prod(q if selected==v else (1-q)/(k-1) for v,q in zip(values,p)) for selected in range(k)]
    best=max(masses)
    q=best/sum(masses)
    return masses.index(best) if round(q*1e7)>=7500000 else -1,q


def scores(k,p,w):
    a,b,c=p
    l,h=sorted((b,c))
    d=1-a
    features=[1,d,l,h,l*h,d*l,d*h,d*l*h,l*l,h*h,d*d]
    learned=math.fsum(v*z for v,z in zip(features,w))
    # Explicitly sum over alternate labels for a fixed original answer.
    alt=decide(k,[0,1,1],p)[0]
    expected=0.
    if alt==1:
        for _ in range(1,k):
            expected+=d/(k-1)*b*c-a*(1-b)/(k-1)*(1-c)/(k-1)
    return dict(learned=learned,order=0,uncertain=d,product=b*c,analytic=expected)


def audit(root):
    assert read(root/'fit.json')==dict(seeds=[2761343,2761344],count=8192,widths=[6,8])
    rows=read(root/'decisions.json.gz')
    groups={}
    checks={}
    for seed in ('282000','283000'):
        raw=read(root/(seed+'.json.gz'))
        z=raw['model']
        theta=z['theta']
        assert theta==learn(int(seed)) and raw['checksum']==fingerprint(z)
        x,y=samples(int(seed),theta)
        w=np.array(z['coef'])
        assert len(x)==z['n'] and (y>0).sum()==z['repairs'] and (y<0).sum()==z['damage']
        assert abs((x.T@x)@w+w-x.T@y).max()<1e-7
        for k in (6,8):
            key=seed+'/'+str(k)
            saved=rows[key]
            p,truth,vals,echo=generate(2761343 if k==6 else 2761344,k,theta)
            assert truth==saved['y'] and len(saved['old'])==len(truth)
            first=[]
            choices={}
            for i,(risk,ans,prior) in enumerate(zip(p,vals,saved['old'])):
                action=ans[0] if round(risk[0]*1e7)>=7500000 else -1
                assert action==prior[0] and abs(risk[0]-prior[1]/1e7)<5.001e-8
                if action>=0:
                    first.append(i)
                    for name,q in scores(k,risk,w).items():
                        choices.setdefault(name,[]).append((-round(q*1e7),i))
            n=len(first)
            initial=sum(vals[i][0]!=truth[i] for i in first)
            tests={}
            groups[key]=dict(n=n,old_wrong=initial,baseline=initial*4,tests=tests)
            for name,ranked in choices.items():
                idx=[i for _,i in sorted(ranked)[:n//4]]
                rec=saved['methods'][name]
                assert rec['idx']==idx==raw['records'][str(k)]['order'][name]
                for case in ('independent','mixed','echo','single','double'):
                    out=rec['changes'][case]
                    assert len(out)==len(idx)
                    stat=dict(asked=len(idx),found=0,repair=0,damage=0,net=0,withdraw=0,
                              lost=0,unchanged=n-len(idx),other=0,cost=4*initial)
                    for i,(act,top) in zip(idx,out):
                        a,b,c=vals[i]
                        v=[a,b]
                        if case=='independent' or (case=='mixed' and not echo[i]):
                            v.append(c)
                        if case=='double':
                            v.append(b if echo[i] else c)
                        result,q=decide(k,v,p[i])
                        assert act==result and abs(top/1e7-q)<5.001e-8
                        old=a==truth[i]
                        stat['found']+=int(not old)
                        stat['cost']+=(1 if act<0 else 4*int(act!=truth[i]))-4*int(not old)
                        if act==a:
                            tag='unchanged'
                        elif act<0:
                            tag='lost' if old else 'withdraw'
                        elif old:
                            tag='damage'
                        else:
                            tag='repair' if act==truth[i] else 'other'
                        stat[tag]+=1
                    stat['net']=stat['repair']-stat['damage']
                    tests.setdefault(case,{})[name]=stat
            checks[key+'/echo']=tests['echo']==tests['single']
            checks[key+'/limit']=all(r['asked']==n//4 for r in tests['independent'].values())
            for case in ('independent','mixed'):
                tag=key+'/'+case
                g=tests[case]
                r=g['learned']
                checks[tag+'/net']=all(r['net']>v for v in (0,g['order']['net'],g['uncertain']['net']))
                checks[tag+'/reference']=r['net']>=.9*g['analytic']['net']
                checks[tag+'/cost']=r['cost']<4*initial
                checks[tag+'/harm']=r['damage']<=r['repair']/5
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Verified learned policy, rankings, reports, and all correction transitions.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
