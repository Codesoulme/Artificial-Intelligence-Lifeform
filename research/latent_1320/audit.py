"""Verify streams and targets, forward-filter all hidden states and replay actions."""
from pathlib import Path
from itertools import product
import sys
import numpy as np
from train import read,ROOT,fit_model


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


def moments(seed):
    rng=np.random.default_rng(seed)
    d=t=0
    freq=[]
    for r in (.01,.05,.12,.30):
        a,b,_,_=generate(rng.random((4,32,4096)),r)
        mask=a!=b
        d+=mask.mean()/4
        t+=(mask[1:]!=mask[:-1]).mean()/4
        freq.append(((a[1:]!=a[:-1]).mean()+(b[1:]!=b[:-1]).mean())/2)
    error=.5-np.sqrt(.25-d/2)
    flip=.5-np.sqrt(.25-t/2)
    return dict(enter=flip/(2*(1-error)),stay=1-flip/(2*error),
                rates=[(x-flip)/(1-2*flip) for x in freq])


def reference(a,b,params,copies):
    # The first source always reports its own noisy value, fixing its error given truth.
    grid=list(product(params['rates'],copies))
    rate=np.array([p for p,c in grid])[:,None]
    copy=np.array([c for p,c in grid])[:,None]
    enter,stay=params['enter'],params['stay']
    marginal=enter/(enter+1-stay)
    def transition(old,new):
        v=np.where(old,stay,enter)
        return np.where(new,v,1-v)
    pairs=list(product((0,1),repeat=2))
    path=[]
    old={}
    for i,(x,z) in enumerate(zip(a,b)):
        cur={}
        for y,r in pairs:
            if i==0:
                w=.5*np.where(x!=y,marginal,1-marginal)*(marginal if r else 1-marginal)
            else:
                w=sum(old[t,s]*(rate if t!=y else 1-rate)*transition(a[i-1]!=t,x!=y)*transition(s,r)
                      for t,s in pairs)
            cur[y,r]=w*((z==x)*copy+(z==(y^r))*(1-copy))
        scale=sum(cur.values()).sum(axis=0)
        old={k:v/scale for k,v in cur.items()}
        path.append((old[1,0]+old[1,1]).sum(axis=0))
    return np.asarray(path)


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
    raw=np.random.default_rng(761320).random((5,128,96))
    assert len(rows)==10 and len(fit)==5
    known=dict(enter=.08,stay=.5,rates=[.01,.05,.12,.3])
    cases=[('base',.08,0.),('copy',.08,1.),('partial',.08,.6),('slow',.02,0.),('fast',.24,0.)]
    for seed in ('282000','283000'):
        info=read(root/(seed+'.json.gz'))
        mfit=moments(int(seed))
        for k,value in mfit.items():
            assert np.allclose(value,info['params'][k],rtol=0,atol=1e-13)
        params,trace=fit_model(int(seed))
        assert trace==info['trace']
        w=params['mixed']
        for case,f,c in cases:
            a,b,_,y=generate(raw[:4],f)
            b[raw[4]<c]=a[raw[4]<c]
            assert fit[case]==dict(a=a.tolist(),b=b.tolist(),truth=y.tolist())
            key=seed+'/'+case
            row=rows[key]
            ref=reference(a,b,dict(enter=.08,stay=.5,rates=[f]),[c])
            assert np.allclose(ref,row['posterior'],rtol=0,atol=1e-12)
            scores={'exact':ref,'mixed':(infer(w,a,b,'mixed')+infer(w,b,a,'mixed'))/2}
            for name,est,modes in [('learned',mfit,[0,.5,1]),('ends',mfit,[0,1]),('known',known,[0,.5,1])]:
                scores[name]=reference(a,b,est,modes)
            for name,v in scores.items():
                if name!='exact':
                    assert np.allclose(v,info['records'][case][name],rtol=0,atol=1e-10)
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
        sums={m:0 for m in ('learned','known','mixed')}
        for case,f,c in cases:
            group=groups[seed+'/'+case]
            v={m:z['late']['risk'] for m,z in group.items()}
            for m in sums:
                sums[m]+=v[m]
            checks[seed+'/'+case+'/gap']=(v['learned']-v['exact'])/9216<=.025
            if case=='partial':
                checks[seed+'/partial']=v['learned']<v['ends']
        checks[seed+'/mixed']=sums['learned']<sums['mixed']
        checks[seed+'/estimate']=abs(sums['known']-sums['learned'])/46080<=.005
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Verified independent hidden-state recursion and all online outcomes.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
