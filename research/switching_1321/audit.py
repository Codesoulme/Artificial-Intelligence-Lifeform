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


def reference(a,b,params,hazard,actual=None):
    copies=(0,.5,1) if actual is None else (0,)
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
    masses=[]
    old={}
    for i,(x,z) in enumerate(zip(a,b)):
        cur={}
        for y,r in pairs:
            if i==0:
                w=.5*np.where(x!=y,marginal,1-marginal)*(marginal if r else 1-marginal)
            else:
                w=sum(old[t,s]*(rate if t!=y else 1-rate)*transition(a[i-1]!=t,x!=y)*transition(s,r)
                      for t,s in pairs)
            if i and hazard:
                cube=w.reshape(-1,3,w.shape[1])
                w=((1-hazard)*cube+(hazard/3)*cube.sum(axis=1,keepdims=True)).reshape(w.shape)
            if actual is not None:
                copy=np.full((1,1),float(actual[i>=64]))
            cur[y,r]=w*((z==x)*copy+(z==(y^r))*(1-copy))
        scale=sum(cur.values()).sum(axis=0)
        old={k:v/scale for k,v in cur.items()}
        path.append((old[1,0]+old[1,1]).sum(axis=0))
        if actual is None:
            z=sum(old.values()).reshape(-1,3,len(x)).sum(axis=0)
            masses.append(np.stack((z[0],z[2]),axis=1))
    return np.asarray(path),np.asarray(masses)


def audit(root):
    fit=read(root/'fit.json')
    rows=read(root/'decisions.json.gz')
    groups={}
    checks={}
    raw=np.random.default_rng(761321).random((4,160,96))
    assert len(rows)==8 and len(fit)==4
    for seed in ('282000','283000'):
        info=read(root/(seed+'.json.gz'))
        est=moments(int(seed))
        for k,value in est.items():
            assert np.allclose(value,info['params'][k],rtol=0,atol=1e-13)
        paths=info['records']
        for first,last in [('up','independent'),('down','copy')]:
            for m in ('static','switch','fresh'):
                for k in ('p','mass'):
                    assert paths[first][m][k][:64]==paths[last][m][k][:64]
        for case,before,after in [('up',0,1),('down',1,0),('copy',1,1),('independent',0,0)]:
            a,b,_,y=generate(raw,.08)
            if before:
                b[:64]=a[:64]
            if after:
                b[64:]=a[64:]
            assert fit[case]==dict(a=a.tolist(),b=b.tolist(),truth=y.tolist())
            key=seed+'/'+case
            row=rows[key]
            ref,_=reference(a,b,dict(enter=.08,stay=.5,rates=[.08]),0,(before,after))
            assert np.allclose(ref,row['posterior'],rtol=0,atol=1e-12)
            scores={'exact':ref}
            confirms={}
            for name,hz in [('switch',1/32),('static',0),('fresh',1)]:
                p,mass=reference(a,b,est,hz)
                scores[name]=p
                assert np.allclose(p,paths[case][name]['p'],rtol=0,atol=1e-10)
                assert np.allclose(mass,paths[case][name]['mass'],rtol=0,atol=1e-10)
                times=[]
                for col in mass[64:,:,after].T:
                    count=0
                    delay=-1
                    for i,x in enumerate(col,1):
                        count=count+1 if x>=.5 else 0
                        if count==4:
                            delay=i
                            break
                    times.append(delay)
                confirms[name]=times
            assert row['confirm']==confirms
            actions={m:np.select([p>=.75,p<=.25],[1,0],default=-1) for m,p in scores.items()}
            assert row['acts']=={m:z.tolist() for m,z in actions.items()}
            masks={}
            for k,i,j in [('all',0,160),('late',64,160),('start',64,72),('middle',72,96),('tail',96,160)]:
                masks[k]=np.zeros_like(y,bool)
                masks[k][i:j]=True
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
                bad=((z!=y)&(z>=0))[64:]
                g[m]['worst']=max(len(run) for bits in bad.T for run in ''.join(map(str,bits.astype(int))).split('0'))
                if m!='exact':
                    ok=sorted(q for q in confirms[m] if q!=-1)
                    n=len(ok)
                    g[m]['confirmed']=n
                    g[m]['median']=(ok[(n-1)//2]+ok[n//2])/2 if n else None
        combined={m:0 for m in ('static','switch','fresh')}
        for c in ('up','down','independent','copy'):
            k=seed+'/'+c
            g=groups[k]
            v=g['switch']
            if c in ('up','down'):
                for m in combined:
                    combined[m]+=g[m]['late']['risk']
                checks[k+'/tail']=(v['tail']['risk']-g['exact']['tail']['risk'])/6144<=.025
                checks[k+'/confirm']=v['confirmed']>=77
            else:
                checks[k]=(v['late']['risk']-g['static']['late']['risk'])/9216<=.01
        for m in ('static','fresh'):
            checks[seed+'/'+m]=combined[m]>combined['switch']
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Verified independent hidden-state recursion and all online outcomes.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
