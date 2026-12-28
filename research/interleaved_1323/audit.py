"""Verify streams and targets, forward-filter all hidden states and replay actions."""
from pathlib import Path
from itertools import product
import sys
import numpy as np
from train import read,ROOT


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


def joint(a,b,params,actual=None,local=False):
    copies=(0,.5,1) if actual is None else (0,)
    grid=list(product(params['rates'],copies))
    rate=np.array([p for p,c in grid])[None,:,None]
    copy=np.array([c for p,c in grid])[None,:,None]
    hz=np.array([0,1/128,1/32,1/8] if actual is None else [0])[:,None,None,None]
    enter,stay=params['enter'],params['stay']
    marginal=enter/(enter+1-stay)
    def transition(old,new):
        v=np.where(old,stay,enter)
        return np.where(new,v,1-v)
    pairs=list(product((0,1),repeat=2))
    path=[]
    old={}
    stats=[]
    for i,(x,z) in enumerate(zip(a,b)):
        cur={}
        for y,r in pairs:
            if i==0:
                w=.5*np.where(x!=y,marginal,1-marginal)*(marginal if r else 1-marginal)
                w=np.broadcast_to(w,(len(hz),len(grid),len(x)))
            else:
                w=sum(old[t,s]*(rate if t!=y else 1-rate)*transition(a[i-1]!=t,x!=y)*transition(s,r)
                      for t,s in pairs)
                if actual is None:
                    cube=w.reshape(4,4,3,len(x))
                    w=((1-hz)*cube+(hz/3)*cube.sum(axis=2,keepdims=True)).reshape(w.shape)
            if actual is not None:
                copy=float(actual[i])
            cur[y,r]=w*((z==x)*copy+(z==(y^r))*(1-copy))
        scale=sum(cur.values()).sum(axis=(0,1))
        old={k:v/scale for k,v in cur.items()}
        if local:
            den=sum(old.values())[0].reshape(4,3,-1).sum(0)
            num=(old[1,0]+old[1,1])[0].reshape(4,3,-1).sum(0)
            stats.append(((den/den.sum(0)).T,(num/den.sum(0)).T))
        mass=sum(old.values()).sum(axis=1)
        pos=(old[1,0]+old[1,1]).sum(axis=1)
        path.append((pos.sum(axis=0),pos/mass))
    main=np.stack([p for p,q in path])
    if local:
        return stats,main
    if actual is not None:
        return main
    splits=np.stack([q for p,q in path])
    return dict(adaptive=main,equal=splits.mean(1),static=splits[:,0],switch=splits[:,2]),mass.T


def replay(a,b,est,rates,agenda):
    groups=[]
    single=[]
    ref=[]
    flat_a=[]
    flat_b=[]
    for k in range(4):
        length=6 if k==3 else 24
        l,r=a[:length,k],b[:length,k]
        terms,p=joint(l,r,est,local=True)
        groups.append(terms)
        single.append(p)
        ref.append(joint(l,r,dict(enter=.08,stay=.5,rates=[.08]),[rates[k]]*len(l)))
    counts=[0]*4
    for k in agenda:
        if k>=0:
            flat_a.append(a[counts[k],k])
            flat_b.append(b[counts[k],k])
            counts[k]+=1
    plain=joint(np.stack(flat_a),np.stack(flat_b),est)[0]['adaptive']
    current=[(np.ones((128,3))/3,np.ones((128,3))/6)]*4
    ix=[-1]*4
    result={k:[] for k in ('flat','speed','shared','separate','select','exact')}
    means=[]
    j=-1
    for address in agenda:
        k=3 if address<0 else address
        if address>=0:
            ix[k]+=1
            current[k]=groups[k][ix[k]]
            j+=1
        mass,positive=current[k]
        # Explicit marginalization over 81 assignments with product or tied prior.
        full=np.ones((128,81))
        num=np.ones_like(full)
        codes=np.asarray(list(product(range(3),repeat=4)))
        for key,(den,top) in enumerate(current):
            full*=den[:,codes[:,key]]
            num*=(top if key==k else den)[:,codes[:,key]]
        tied=np.all(codes==codes[:,0:1],axis=1)
        u=full[:,tied].sum(1)*27
        v=num[:,tied].sum(1)*27
        means.append(float(np.mean(u/(u+full.sum(1)))))
        result['shared'].append(v/u)
        result['separate'].append(positive.sum(1))
        result['select'].append((num.sum(1)+v)/(full.sum(1)+u))
        result['flat'].append(plain[j])
        result['speed'].append(single[k][ix[k]])
        result['exact'].append(ref[k][ix[k]])
    return {m:np.array(p) for m,p in result.items()},np.array(means)


def audit(root):
    fit=read(root/'fit.json')
    rows=read(root/'decisions.json.gz')
    groups={}
    checks={}
    conditions=dict(own=[0,0,0,0],echo=[1,1,1,1],pair=[0,1,0,1],partial=[.2,.8,.6,.4])
    conditions['except']=[1,1,1,0]
    assert fit==dict(seed=761323,batch=128,rounds=24,conditions=conditions)
    raw=np.random.default_rng(761323).random((5,24,4,128))
    a,b,_,truth=generate(raw[:4].reshape(4,24,-1),.08).reshape(4,24,4,128)
    agenda=[0,1,2,3]*3+[0,1,2]*18+[-1]+[0,1,2,3]*3
    assert len(rows)==10
    indices=[agenda[:i+1].count(k)-1 if k!=-1 else 2 for i,k in enumerate(agenda)]
    y=np.stack([truth[i,k] for i,k in zip(indices,agenda)])
    for seed in ('282000','283000'):
        info=read(root/(seed+'.json.gz'))
        est=moments(int(seed))
        for k,value in est.items():
            assert np.allclose(value,info['params'][k],rtol=0,atol=1e-13)
        for case,rates in conditions.items():
            obs=b.copy()
            for k,r in enumerate(rates):
                use=raw[4,:,k]<r
                obs[:,k][use]=a[:,k][use]
            key=seed+'/'+case
            row=rows[key]
            archive=info['records'][case]
            scores,weight=replay(a,obs,est,rates,agenda)
            assert np.max(abs(weight-row['weight']))<5.1e-9 and row['weight']==archive['weights']
            ref=scores.pop('exact')
            for m,p in scores.items():
                assert np.max(abs(p-np.array(archive['p'][m])*1e-6))<5.001e-7
            for m in ('separate','speed'):
                assert np.array_equal(scores[m][11],scores[m][66])
            actions={m:np.select([p>=.75,p<=.25],[1,0],default=-1) for m,p in scores.items()}
            assert archive['acts']=={m:v.tolist() for m,v in actions.items()}
            actions['exact']=np.select([ref>=.75,ref<=.25],[1,0],default=-1)
            assert row['acts']=={m:v.tolist() for m,v in actions.items()}
            masks={'all':np.array(agenda)>=0,'rare':np.array(agenda)==3,'delay':np.array(agenda)<0}
            g=groups[key]={}
            for m,z in actions.items():
                g[m]={}
                loss=np.select([z==1,z==0],[4-4*ref,4*ref],default=1.)
                assert np.all(loss>=np.minimum(1.,4*np.minimum(ref,1-ref))-1e-12)
                if m=='exact':
                    assert np.allclose(loss,np.minimum(1.,4*np.minimum(ref,1-ref)))
                for part,mask in masks.items():
                    c=int(((y==z)&mask[:,None]).sum())
                    n=int(mask.sum())*128
                    d=int(((z==-1)&mask[:,None]).sum())
                    wrong=n-c-d
                    g[m][part]=dict(total=n,correct=c,wrong=wrong,defer=d,cost=4*wrong+d,
                                    risk=round(float(loss[mask].sum()),6))
                old,now=z[11],z[66]
                g[m]['revision']=dict(changed=int((old!=now).sum()),
                    fixed=int(((old>=0)&(old!=y[11])&(now==y[11])).sum()),
                    spoiled=int(((old==y[11])&(now>=0)&(now!=y[11])).sum()))
        def diff(m,cases,part='all'):
            return sum(groups[seed+'/'+c]['select'][part]['risk']-groups[seed+'/'+c][m][part]['risk'] for c in cases)
        checks[seed+'/flat']=diff('flat',conditions)<0
        checks[seed+'/speed']=diff('speed',conditions)<0
        checks[seed+'/protect']=diff('shared',['except','partial','pair'])<0
        checks[seed+'/transfer']=diff('separate',['own','echo'])<0
        checks[seed+'/except']=diff('separate',['except'],'rare')/768<=.02
        checks[seed+'/delay']=diff('flat',conditions,'delay')<0
        checks[seed+'/retain']=all(not groups[seed+'/'+c]['separate']['revision']['changed'] for c in conditions)
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Verified independent hidden-state recursion and all online outcomes.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
