"""Verify task derivatives, frozen parameters, timing, and exact old loss."""
from time import perf_counter_ns as clock
import numpy as np
from margin import (ctx,net,prior,learn,task,duel,run,init,lesson,schedule,
                    fingerprint,stop,ARMS,common)


def scalar():
    z=np.array([[.2,.1,.8,-.1],[-.5,.2,-.1,.7],[.6,.9,.7,-.3]],float)[:,None,:]
    labels=np.array([[1],[1],[3]])
    def value(a):
        u,v,w=a[:,0,:]
        d=lambda x:x[1]-max(x[0],x[2],x[3])
        return (np.log1p(np.exp(-d(u)))+np.log1p(np.exp(d(v)))+np.log(np.exp(w-w[3]).sum()))/3
    x=net.Tensor(z.copy(),track=True);r=task(x,labels,net)
    assert abs(r.v-value(z))<1e-12;r.backward()
    checks=[]
    for i in np.ndindex(z.shape):
        h=np.zeros_like(z);h[i]=1e-5
        error=abs((value(z+h)-value(z-h))/2e-5-x.g[i])
        assert error<=1e-7;checks.append(float(error))
    for pos in (True,False):
        x=net.Tensor(np.zeros(4),track=True);v=duel(x,2,pos);v.backward()
        sign=1 if pos else -1
        assert np.array_equal(x.g,sign*np.array([.5,0.,-.5,0.]))
        for direction in (-1,1):
            x=net.Tensor(direction*np.array([1e4,0.,-1e4,0.]),track=True)
            r=duel(x,2,pos);r.backward()
            assert np.isfinite(r.v) and np.isfinite(x.g).all()
    return checks


def trial(p,w,proj,seed,cue):
    i,rows=next((i,r) for i,r in enumerate(schedule(seed)) if r[0][1][2]==cue)
    data=lesson(rows);x,s,y,mask,n,opt=data
    base=ctx.run(p,w,'cue',proj,data,True,grad=True)
    original=run(p,w,proj,data,'original')
    assert learn.signature(base)==learn.signature(original)
    assert fingerprint(base['projection'])==fingerprint(original['projection'])
    active=run(p,w,proj,data,'margin')
    assert all(learn.signature(base)[k]==learn.signature(active)[k] for k in ('scores','keys','state'))
    assert fingerprint(base['projection'])!=fingerprint(active['projection'])
    z=y.copy();z[:,1]=z[:,1]%4+1
    future=run(p,w,proj,(x,s,z,mask,n,opt),'margin')
    for k in ('scores','keys','state'):assert learn.signature(active)[k]==learn.signature(future)[k]
    before=run(p,w,proj,data,'margin',mode='off')
    assert fingerprint(before['state'])==fingerprint(net.start(p,3))
    assert np.array_equal(before['scores'],net.forward(p,data,mode='off',tick=stop)['scores'])
    assert all(not a.any() for a in before['projection'].values())
    assert np.array_equal(active['scores'][:,0],before['scores'][:,0])
    assert np.array_equal(active['scores'][2],before['scores'][2])
    dbl={k:v.astype(float) for k,v in p.items()};gate=w.astype(float)
    u={k:v.astype(float) for k,v in proj.items()};tests={}
    for arm,record in zip(ARMS,(original,active),strict=True):
        result=run(dbl,gate,u,data,arm);rng=np.random.default_rng(seed+cue);items={}
        for k,g in result['projection'].items():
            norm=float(np.linalg.norm(g));assert norm>=1e-8
            rnd=rng.normal(size=g.shape);items[k]=[]
            for d in (g/norm,rnd/np.linalg.norm(rnd)):
                values=[run(dbl,gate,{**u,k:u[k]+a*1e-5*d},data,arm,grad=False)['loss'] for a in (-1,1)]
                target=float(np.vdot(g,d));err=abs((values[1]-values[0])/2e-5-target)
                assert err<=1e-7
                items[k].append(dict(norm=norm,target=target,loss=values,error=err))
        updated={k:v.copy() for k,v in proj.items()}
        zeros=lambda:{k:np.zeros_like(v) for k,v in proj.items()}
        net.adam(updated,record['projection'],zeros(),zeros(),1,.001)
        assert set(updated)=={'m2','m4'} and all(not np.array_equal(updated[k],proj[k]) for k in updated)
        tests[arm]=dict(signature=learn.signature(record),grad=fingerprint(record['projection']),
                        simulated=fingerprint(updated),tests=items)
    return dict(step=i+1,rows=rows,cue=cue,arms=tests,reference=learn.signature(base),
                referenceGrad=fingerprint(base['projection']),native=before['scores'].tolist(),
                future=learn.signature(future))


def check(dest,base,gate,seed,trained):
    start=clock();p,w,u,identity=init(base,gate,seed,trained)
    errors=scalar();trials=[trial(p,w,u,seed,c) for c in (34,35)]
    ctx.unchanged(identity,p,w,u);stop();dest.mkdir(parents=True,exist_ok=False)
    prior.dump(dest/'check.json',dict(identity=identity,scalar=errors,trials=trials))
    prior.dump(dest/'time.json',dict(ns=clock()-start));print('checked',seed,flush=True)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    check(**vars(common().parse_args()))
