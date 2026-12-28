"""Reconstruct report generation and enumerate labels with scalar likelihoods."""
from pathlib import Path
import sys
import numpy as np
from train import ROOT,read,learn,fingerprint


def replay():
    n=4096
    rng=np.random.default_rng(761341)
    state=rng.integers(2,size=(n,3)).astype(bool)
    states=[state]
    for _ in range(12):
        states.append(states[-1]^(rng.random((n,3))<.04))
    hits=[rng.random((n,3))<np.where(u,.90,.20) for u in states]
    y=rng.integers(6,size=n).tolist()
    d=rng.integers(1,6,size=(n,3)).tolist()
    x=[[v if hits[-1][i,j] else (v+d[i][j])%6 for j in range(3)] for i,v in enumerate(y)]
    gate=rng.random(n)
    rng=np.random.default_rng(761342)
    truth=rng.integers(6,size=n).tolist()
    delta=rng.integers(1,6,size=(n,2)).tolist()
    ok=rng.random((n,2))<.55
    pair=[[v if ok[i,j] else (v+delta[i][j])%6 for j in range(2)] for i,v in enumerate(truth)]
    toss=rng.random(n)
    return hits[:-1],x,y,gate,pair,toss


def scalar(bits,t):
    high,low,rate=t
    a=b=.5
    for ok in bits:
        a*=high if ok else 1-high
        b*=low if ok else 1-low
        a,b=(1-rate)*a+rate*b,rate*a+(1-rate)*b
    return (high*a+low*b)/(a+b)


def predict(obs,probs,mask,copy):
    mass=[]
    for candidate in range(6):
        v=1.
        for j,(x,q) in enumerate(zip(obs,probs)):
            if mask&(1<<j):
                term=q if candidate==x else (1-q)/5
                if j==1 and copy:
                    term=copy*(obs[0]==obs[1])+(1-copy)*term
                v*=term
        mass.append(v)
    best=max(mass)
    confidence=best/sum(mass)
    return mass.index(best) if round(1e7*confidence)>=7500000 else -1,confidence


def audit(root):
    assert read(root/'fit.json')==dict(seed=761341,count=4096)
    rows=read(root/'decisions.json.gz')
    bits,orig,y,gate,pair,toss=replay()
    groups={}
    checks={}
    twins={}
    for seed in ('282000','283000'):
        theta=learn(int(seed))
        raw=read(root/(seed+'.json.gz'))
        assert theta==rows[seed]['theta']==raw['theta']
        assert raw['checksum']==fingerprint(raw['state'])
        probs=[[scalar([u[i,j] for u in bits],theta) for j in range(3)] for i in range(4096)]
        for i,p in enumerate(probs):
            for j,q in enumerate(p):
                assert abs(q-(theta[1]+raw['state']['local'][i][j]*(theta[0]-theta[1])))<1e-11
        mu=sum(theta[:2])/2
        chance=mu*mu+5*((1-mu)/5)**2
        matched=[i for i,x in enumerate(orig) if x[0]==x[1]]
        twin=twins[seed]=dict(same=len(matched),partial={},different=[])
        for case,rate in [('independent',0.),('partial',.5),('full',1.)]:
            base=seed+'/'+case
            k=sum(int(u<rate or a==b) for u,(a,b) in zip(toss,pair))
            r=max(0.,min(1.,1-(4096-k)/4096/(1-chance)))
            assert abs(r-rows[seed]['rates'][case])<1e-12
            checks[base+'/estimate']=abs(rate-r)<=.04
            for stage in ('0','1'):
                rec=rows[seed]['records'][case+'/'+stage]
                assert fingerprint(dict(items=rec['estimated']))==raw['records'][case]['checks'][stage]
                before=stage=='0'
                g=groups[base+'/'+stage]={}
                count=diff=0
                for i,(a,b,c) in enumerate(orig):
                    echo=bool(gate[i]<rate)
                    if echo:
                        b=a
                    x=[a,b,c]
                    p=probs[i]
                    if case=='partial' and a==b:
                        count+=1
                        diff+=int(predict(x,p,7 if before else 6,0.)[0]!=predict(x,p,5 if before else 4,0.)[0])
                    for m in ('estimated','rate','naive','equal','origin'):
                        copy=r if m=='estimated' else rate if m=='rate' else 0.
                        use_b=(not echo if m=='origin' else b!=a if m=='equal' else before or copy<=.1)
                        use_c=m!='equal' or a!=c
                        mask=int(before)+2*int(use_b)+4*int(use_c)
                        act,prob=predict(x,p,mask,copy if before else 0.)
                        v,score,saved=rec[m][i]
                        assert v==act and saved==mask and abs(score/1e7-prob)<5.001e-8
                        z=g.setdefault(m,dict(right=0,wrong=0,skip=0,cost=0,retained=0,lost=0,eligible=0))
                        z['right' if act==y[i] else 'skip' if act<0 else 'wrong']+=1
                        z['cost']+=1 if act<0 else 4 if act!=y[i] else 0
                        z['retained']+=int(use_b and echo)
                        z['lost']+=int(not echo and not use_b)+int(not use_c)
                        z['eligible']+=1+int(not echo)
                if case=='partial':
                    twin['partial'][stage]=dict(n=count,different=diff)
                if before:
                    checks[base+'/cost']=g['estimated']['cost']/g['rate']['cost']<=1.05
                    if rate:
                        checks[base+'/improve']=g['estimated']['cost']<g['naive']['cost']
                else:
                    z=g['estimated']
                    checks[base+'/clean']=not z['retained']
                    checks[base+'/preserve']=z['lost']/z['eligible']<=.05
                    checks[base+'/origin']=not(g['origin']['retained']+g['origin']['lost'])
        assert twin['partial']==rows[seed]['twins']
        for stage in ('0','1'):
            same=rows[seed]['records']['independent/'+stage]['origin']
            dup=rows[seed]['records']['full/'+stage]['origin']
            twin['different'].append(sum(same[i][0]!=dup[i][0] for i in matched))
    assert read(root/'score.json')==dict(groups=groups,checks=checks,twins=twins,keep=all(checks.values()))
    print('Verified independent, copied and common-input histories.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
