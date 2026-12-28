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
    hz=np.zeros((1,1,1,1))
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
    raise ValueError('specify local or actual')


def replay(a,b,est,rates,order):
    choices=[(0,),(1,),(2,),(1,2),(0,2),(0,1),(0,1,2)]
    sums=[]
    refs=[]
    for k in range(8):
        x,z=a[:,k],b[:,k]
        stats,_=joint(x,z,est,local=True)
        sums.append(stats)
        refs.append(joint(x,z,dict(enter=.08,stay=.5,rates=[.08]),[rates[k]]*16))
    current={}
    out={m:[] for m in ('population','binary','shared','separate','exact')}
    for k,i in order:
        current[k]=sums[k][i]
        likelihood=[]
        positive=[]
        for subset in choices:
            coef=np.ones(64)
            for addr,(den,_) in current.items():
                if addr!=k:
                    coef*=den[:,subset].mean(axis=1)
            likelihood.append(coef*current[k][0][:,subset].mean(axis=1))
            positive.append(coef*current[k][1][:,subset].mean(axis=1))
        def marginal(values):
            u=np.mean(values[:3],0)
            v=np.mean(values[3:6],0)
            w=values[6]
            return {'population':u+2*v+w,'binary':u+w,'separate':w,'shared':u}
        mass=marginal(likelihood)
        for m,v in marginal(positive).items():
            out[m].append(v/mass[m])
        out['exact'].append(refs[k][i])
    return {m:np.array(v) for m,v in out.items()}


def audit(root):
    fit=read(root/'fit.json')
    rows=read(root/'decisions.json.gz')
    groups={}
    checks={}
    conditions=dict(own=[0]*8,echo=[1]*8,alternating=[0,1]*4,half=[0,.5]*4,
                    exception=[1]*7+[0],continuous=[.1,.9,.3,.7,.2,.8,.6,.4])
    assert fit==dict(seed=761324,batch=64,conditions=conditions)
    rng=np.random.default_rng(761324)
    seq=[]
    for turn in range(16):
        seq.extend(rng.permutation(7).tolist())
        if turn<2 or turn>13:
            seq.append(7)
    order=[(k,seq[:j].count(k)) for j,k in enumerate(seq)]
    raw=rng.random((5,16,8,64))
    a,b,_,truth=generate(raw[:4].reshape(4,16,-1),.08).reshape(4,16,8,64)
    assert len(rows)==12 and len(order)==116
    y=np.stack([truth[i,k] for k,i in order])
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
            scores=replay(a,obs,est,rates,order)
            assert row['resumed']==58 and archive['snapshot']['body']['params']==info['params']
            ref=scores.pop('exact')
            for m,p in scores.items():
                assert np.max(abs(p-np.array(archive['p'][m])*1e-6))<5.001e-7
            for j,m in enumerate(('population','binary','separate','shared')):
                assert np.allclose(scores[m][58:,0],np.array(archive['suffix'])[:,j],atol=1e-11,rtol=0)
            actions={m:np.select([p>=.75,p<=.25],[1,0],default=-1) for m,p in scores.items()}
            assert archive['acts']=={m:v.tolist() for m,v in actions.items()}
            actions['exact']=np.select([ref>=.75,ref<=.25],[1,0],default=-1)
            assert row['acts']=={m:v.tolist() for m,v in actions.items()}
            early=np.array([i<4 for k,i in order])
            masks=dict(all=early|~early,rare=np.array(seq)==7,early=early,late=~early)
            g=groups[key]={}
            for m,z in actions.items():
                g[m]={}
                loss=np.select([z==1,z==0],[4-4*ref,4*ref],default=1.)
                assert np.all(loss>=np.minimum(1.,4*np.minimum(ref,1-ref))-1e-12)
                if m=='exact':
                    assert np.allclose(loss,np.minimum(1.,4*np.minimum(ref,1-ref)))
                for part,mask in masks.items():
                    c=int(((y==z)&mask[:,None]).sum())
                    n=int(mask.sum())*64
                    d=int(((z==-1)&mask[:,None]).sum())
                    wrong=n-c-d
                    g[m][part]=dict(total=n,correct=c,wrong=wrong,defer=d,cost=4*wrong+d,
                                    risk=round(float(loss[mask].sum()),6))
        def diff(m,cases,part='all'):
            return sum(groups[seed+'/'+c]['population'][part]['risk']-groups[seed+'/'+c][m][part]['risk'] for c in cases)
        for m in ('binary','shared'):
            checks[seed+'/'+m]=diff(m,['alternating','half'])<0
        for c in ('own','echo'):
            checks[seed+'/'+c]=diff('binary',[c])/7424<=.01
        checks[seed+'/all']=diff('separate',conditions)<0
        checks[seed+'/exception']=diff('separate',['exception'],'rare')/256<=.02
        checks[seed+'/resume']=sum(rows[seed+'/'+c]['resumed'] for c in conditions)==348
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Verified independent hidden-state recursion and all online outcomes.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
