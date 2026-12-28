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


def joint(a,b,params,actual=None):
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
        mass=sum(old.values()).sum(axis=1)
        pos=(old[1,0]+old[1,1]).sum(axis=1)
        path.append((pos.sum(axis=0),pos/mass))
    main=np.stack([p for p,q in path])
    if actual is not None:
        return main
    splits=np.stack([q for p,q in path])
    return dict(adaptive=main,equal=splits.mean(1),static=splits[:,0],switch=splits[:,2]),mass.T


def audit(root):
    fit=read(root/'fit.json')
    rows=read(root/'decisions.json.gz')
    groups={}
    checks={}
    cases=['independent','copy','up','down','many_up','many_down']
    assert fit==dict(seed=761322,shape=[4,192,48],cases=cases)
    a,b,_,y=generate(np.random.default_rng(761322).random((4,192,48)),.08)
    assert len(rows)==12
    for seed in ('282000','283000'):
        info=read(root/(seed+'.json.gz'))
        est=moments(int(seed))
        for k,value in est.items():
            assert np.allclose(value,info['params'][k],rtol=0,atol=1e-13)
        paths=info['records']
        for case,plan in zip(cases,['000000','111111','001111','110000','010101','101010']):
            base=cases[int(plan[0])]
            modes=np.repeat(list(map(int,plan)),32)
            obs=b.copy()
            obs[modes==1]=a[modes==1]
            key=seed+'/'+case
            row=rows[key]
            ref=joint(a,obs,dict(enter=.08,stay=.5,rates=[.08]),modes)
            scores,mass=joint(a,obs,est)
            assert np.allclose(mass,paths[case]['weights'],rtol=0,atol=1e-10)
            assert np.max(abs(np.mean(mass,0)-row['weight']))<5.1e-9
            for name,p in scores.items():
                assert np.max(abs(p-np.array(paths[case]['p'][name])/1e6))<5.001e-7
                for field in ('p','acts'):
                    assert paths[case][field][name][:32]==paths[base][field][name][:32]
            actions={m:np.select([p>=.75,p<=.25],[1,0],default=-1) for m,p in scores.items()}
            assert paths[case]['acts']=={m:z.tolist() for m,z in actions.items()}
            actions['exact']=np.select([ref>=.75,ref<=.25],[1,0],default=-1)
            assert row['acts']=={m:z.tolist() for m,z in actions.items()}
            masks={}
            for k,i in [('all',0),('late',64),('tail',128)]:
                masks[k]=np.zeros_like(y,bool)
                masks[k][i:]=True
            if case.startswith('many'):
                for k in ('start','rest'):
                    mask=np.zeros_like(y,bool)
                    for i in [32,64,96,128,160]:
                        mask[i:i+8] = k=='start'
                        mask[i+8:i+32] = k=='rest'
                    masks[k]=mask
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
        combined={m:0 for m in ('static','switch','adaptive')}
        diff=0
        for case in cases:
            k=seed+'/'+case
            g=groups[k]
            v={m:z['late']['risk'] for m,z in g.items()}
            diff+=v['equal']-v['adaptive']
            if case in ('copy','independent'):
                checks[k]=(v['adaptive']-v['static'])/6144<=.01
            else:
                for m in combined:
                    combined[m]+=v[m]
                if case in ('up','down'):
                    checks[k]=(g['adaptive']['tail']['risk']-g['exact']['tail']['risk'])/3072<=.025
        checks[seed+'/static']=combined['adaptive']<combined['static']
        checks[seed+'/switch']=(combined['adaptive']-combined['switch'])/24576<=.005
        checks[seed+'/equal']=diff>0
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Verified independent hidden-state recursion and all online outcomes.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
