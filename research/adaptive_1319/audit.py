"""Verify streams and targets, forward-filter all hidden states and replay actions."""
from pathlib import Path
from itertools import product
import sys
import numpy as np
from train import read,ROOT,courses,fit_model,estimate


def generate(raw,rate):
    y=(raw[0,0]<.5).astype(int)
    e=(raw[1:,0]<4/29).astype(int)
    saved=[]
    for i in range(raw.shape[1]):
        if i:
            y=(y+(raw[0,i]<rate))%2
            e=(raw[1:,i]<(.08+.42*e)).astype(int)
        saved.append(np.vstack([(e+y)%2,y]))
    return np.stack(saved,axis=1)


def check_training(seed):
    rng=np.random.default_rng(seed)
    ctrl=np.random.default_rng(seed)
    for source in (rng,ctrl):
        source.normal(0,.15,(18,12))
        source.normal(0,.15,13)
    rate=estimate(rng)
    a,b,*_=generate(ctrl.random((4,24,8192)),.08)
    assert 0<=rate<.5 and abs((a!=b).mean()-2*rate*(1-rate))<1e-12
    for i in range(600):
        batch=courses(rng,rate)
        raw=ctrl.random((4,32,64))
        change=np.take([.01,.05,.12,.30],ctrl.integers(4,size=64))
        copy=ctrl.integers(4,size=64)==0
        for name,(x,y,r) in batch.items():
            a,b,c,_=generate(raw,.08 if name=='fixed' else change)
            if name!='fixed':
                b[:,copy]=a[:,copy]
            assert np.array_equal(y,c) and np.all(r==rate)
            assert np.array_equal(x,inputs(a,b,name))
    return rate


def inputs(a,b,name):
    d=np.zeros(a.shape[1])
    j=np.zeros(a.shape[1])
    out=[]
    for i,(u,z) in enumerate(zip(a,b)):
        if name=='stats':
            d+=abs(u-z)
            if i:
                j+=abs(u-a[i-1])+abs(z-b[i-1])
        out.append(np.stack([2*u-1,2*z-1,abs(u-z),np.ones_like(u),d/(i+1),j/max(1,2*i)],axis=1))
    return np.stack(out)


def reference(a,b,rate,copy):
    states=list(product(range(2),repeat=2 if copy else 3))
    def trans(s,t):
        w=rate if s[0]!=t[0] else 1-rate
        for prev,nxt in zip(s[1:],t[1:]):
            x=.5 if prev else .08
            w*=x if nxt else 1-x
        return w
    jump=np.array([[trans(s,t) for t in states] for s in states])
    base=np.array([.5*np.prod([4/29 if e else 25/29 for e in s[1:]]) for s in states])
    assert np.allclose(base@jump,base) and np.allclose(jump.sum(1),1)
    dist=np.tile(base,(a.shape[1],1))
    history=[]
    for i,(u,v) in enumerate(zip(a,b)):
        if i:
            dist=dist@jump
        for j,s in enumerate(states):
            match=(u==(s[0]+s[1])%2)
            if not copy:
                match&=v==(s[0]+s[2])%2
            dist[:,j]*=match
        dist/=dist.sum(axis=1,keepdims=True)
        history.append(dist@np.array([s[0] for s in states]))
    return np.stack(history)


def infer(wv,a,b,m):
    w,v=wv
    h=np.zeros((12,a.shape[1]))
    out=[]
    for x in inputs(a,b,m):
        h=np.tanh(w[:12].T@h+w[12:].T@x.T)
        out.append(.5+.5*np.tanh((v[:-1]@h+v[-1])*.5))
    return np.asarray(out)


def audit(root):
    fit=read(root/'fit.json')
    rows=read(root/'decisions.json.gz')
    groups={}
    checks={}
    raw=np.random.default_rng(761319).random((4,128,96))
    assert len(rows)==8 and len(fit)==4
    for seed in ('282000','283000'):
        info=read(root/(seed+'.json.gz'))
        rate=check_training(int(seed))
        params,trace=fit_model(int(seed))
        assert trace==info['trace'] and set(params)=={'stats','mixed','fixed'}
        assert trace['stats']['rate']==rate
        for case,f in [('base',.08),('copy',.08),('slow',.02),('fast',.24)]:
            a,b,_,y=generate(raw,f)
            if case=='copy':
                b=a
            assert fit[case]==dict(a=a.tolist(),b=b.tolist(),truth=y.tolist())
            key=seed+'/'+case
            row=rows[key]
            ref=reference(a,b,f,case=='copy')
            assert np.allclose(ref,row['posterior'],rtol=0,atol=1e-12)
            scores={'exact':ref}
            for m,w in params.items():
                p=(infer(w,a,b,m)+infer(w,b,a,m))/2
                assert np.allclose(p,info['records'][case][m],rtol=0,atol=1e-10)
                scores[m]=p
            actions={'last':a,'agree':np.where(a==b,b,-1)}
            for m,p in scores.items():
                actions[m]=np.select([p>=.75,p<=.25],[1,0],default=-1)
            assert row['acts']=={m:z.tolist() for m,z in actions.items()}
            prefix=np.zeros_like(y,bool)
            prefix[:32]=True
            masks={'all':np.ones_like(prefix),'early':prefix,'late':~prefix}
            g=groups[key]={}
            for m,z in actions.items():
                g[m]={}
                loss=np.select([z==1,z==0],[4-4*ref,4*ref],default=1.)
                assert np.all(loss>=np.minimum(1.,4*np.minimum(ref,1-ref))-1e-12)
                if m=='exact':
                    assert np.allclose(loss,np.minimum(1.,4*np.minimum(ref,1-ref)))
                for part,mask in masks.items():
                    c=int(((y==z)&mask).sum())
                    n=int(mask.sum())
                    d=int(((z==-1)&mask).sum())
                    wrong=n-c-d
                    g[m][part]=dict(total=n,correct=c,wrong=wrong,defer=d,cost=4*wrong+d,
                                    risk=round(float(loss[mask].sum()),6))
    for seed in ('282000','283000'):
        sums={m:0 for m in ('stats','fixed','mixed')}
        for case in ('slow','base','fast','copy'):
            group=groups[seed+'/'+case]
            v={m:z['late']['risk'] for m,z in group.items()}
            for m in sums:
                sums[m]+=v[m]
            checks[seed+'/'+case+'/gap']=(v['stats']-v['exact'])/9216<=.04
            if case=='copy':
                checks[seed+'/copy']=v['stats']<v['last']
            if case=='base':
                checks[seed+'/base']=(v['stats']-v['fixed'])/9216<=.01
        for m in ('fixed','mixed'):
            checks[seed+'/sum/'+m]=sums[m]>sums['stats']
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Verified independent hidden-state recursion and all online outcomes.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
