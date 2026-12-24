import numpy as np
from portable1102 import N,GROUPS,ACTIONS,course,features,material
from experience_bank import initialize,observe,act,encode,transpose as tr


def reveal():
    rng=np.random.default_rng(110200);b=rng.normal(size=(N,4,7))/np.sqrt(6);omega=rng.uniform(3,7,(N,4));phase=rng.uniform(0,2*np.pi,(N,4))
    ids=np.repeat(np.arange(4),3)[rng.random((N,12)).argsort(1)];ids=np.concatenate([np.zeros((N,1),int),ids],1)
    course(rng,N);shape=(N,12,4);rng.random(shape);rng.uniform(-.75,.75,shape);noise=rng.normal(0,.12,shape)
    rng=np.random.default_rng(110300);u=ACTIONS[rng.random(shape).argsort(2)];extra=np.stack([rng.uniform(-.75,.75,shape),u],-1)
    return dict(b=b,omega=omega,phase=phase,ids=ids,noise=noise,extra=extra,additional=rng.normal(0,.12,shape))


def true_basis(h,x,r,k):
    a=features(x,'poly')
    if k=='poly':return a
    rows=np.arange(N);f=h['omega'][rows,r,None];p=h['phase'][rows,r,None]
    return np.concatenate([a,(np.sin(f*x[...,0]+p)*x[...,1])[...,None]],-1)


def outcome(h,x,r,k):
    v=true_basis(h,x,r,k);return (v@h['b'][np.arange(N),r,:v.shape[-1],None])[...,0]


def validate(h,first,d,g):
    assert not np.isin(h['extra'][...,0],d['q'][...,0]).any()
    for k in GROUPS:
        for t in range(13):
            r=h['ids'][:,t];x=first['x'] if t==0 else d['x'][:,t-1];q=first['q'] if t==0 else d['q'][:,t-1];goal=first['target'] if t==0 else d['target'][:,t-1]
            y=outcome(h,x,r,k);best=np.abs(outcome(h,q,r,k).reshape(N,16,4)-goal[...,None]).argmin(-1)
            assert np.array_equal(best,g[k][:,t])
            if t==0:np.testing.assert_allclose(y,first[k],atol=1e-13,rtol=1e-13)
            else:np.testing.assert_allclose(y+h['noise'][:,t-1],d[k][:,t-1],atol=1e-13,rtol=1e-13)


def original(p,first,d,k,tick):
    model=initialize(p,first['x'],first[k],3);a=[];routes=[]
    for t in range(12):
        tick();model,r=observe(p,model,d['x'][:,t],d[k][:,t]);routes.append(r)
        a.append(act(p,model,r,d['q'][:,t],d['target'][:,t]))
    return np.stack(a,1),np.stack(routes,1)


def interventions(p,h,first,d,k,mode,tick):
    exact=mode!='identity';more=mode=='eight';clean=mode in ('clean','least');ols=mode=='least';rows=np.arange(N)
    def basis(x,r):return true_basis(h,x,r,k) if exact else encode(p,x)
    x=basis(first['x'],h['ids'][:,0]);w=x.shape[-1];assert (np.linalg.matrix_rank(x)==w).all() or not exact
    old=tr(x)@np.linalg.solve(x@tr(x)+.001*np.eye(8),first[k][...,None]);ans=[];count=np.zeros((N,4),int)
    gram=np.broadcast_to(.04*np.eye(w),(N,4,w,w)).copy();rhs=np.zeros((N,4,w,1));orig=np.zeros((N,4,12,w));target=np.zeros((N,4,12,1))
    for t in range(12):
        tick();r=h['ids'][:,t+1];mask=r>0;x=basis(d['x'][:,t],r);y=d[k][:,t]
        if clean:y=outcome(h,d['x'][:,t],r,k)
        if more:
            u=h['extra'][:,t];x=np.concatenate([x,basis(u,r)],1);y=np.concatenate([y,outcome(h,u,r,k)+h['additional'][:,t]],1)
        y=y[...,None];gram[rows,r]+=tr(x)@x;rhs[rows,r]+=tr(x)@y
        count[rows,r]+=1;m=np.linalg.solve(gram[rows,r],rhs[rows,r]);m[~mask]=old[~mask]
        if ols:
            where=(count[rows,r]-1)[:,None]*4+np.arange(4);orig[rows[:,None],r[:,None],where]=x;target[rows[:,None],r[:,None],where]=y
            ix=mask&(count[rows,r]==3);xx=orig[ix,r[ix]];yy=target[ix,r[ix]]
            if len(xx):
                assert (np.linalg.matrix_rank(xx)==w).all();m[ix]=np.linalg.pinv(xx)@yy
        pred=(basis(d['q'][:,t],r)@m).reshape(N,16,4);ans.append(np.abs(pred-d['target'][:,t,:,None]).argmin(2).astype('b'))
    assert (count==3).all();return np.stack(ans,1)


def occurrence(ids):
    same=ids[:,:,None]==ids[:,None,:];return np.tril(same).sum(2)


def measure(a,h,g,k):
    draw=np.random.default_rng(110301).integers(N,size=(4000,N));ids=h['ids'][:,1:];num=occurrence(ids)
    def ci(v):
        x=v[:,6:].mean(1);return [float(x.mean()),*np.quantile(x[draw].mean(1),[.025,.975]).tolist()]
    hit={name:(v==g[k][:,1:]).mean(-1) for name,v in a.items()};curves={}
    for name,v in hit.items():curves[name]=[float(v[(num==j)&(ids>0)].mean()) for j in (1,2,3)]
    assert curves['least'][2]==1.
    identity=hit['identity']-hit['raw'];basis=hit['basis']-hit['identity']
    return dict(last={name:ci(v) for name,v in hit.items() if name!='least'},curves=curves,identity=ci(identity),feature=ci(basis),contrast=ci(basis-identity),more=ci(hit['eight']-hit['basis']),clean=ci(hit['clean']-hit['basis']))
