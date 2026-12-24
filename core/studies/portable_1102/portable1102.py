import numpy as np
from response1085 import ACTIONS,course,features
N=96
GROUPS=('poly','wave')


def material():
    rng=np.random.default_rng(110200);b=rng.normal(size=(N,4,7))/np.sqrt(6);omega=rng.uniform(3,7,(N,4));phase=rng.uniform(0,2*np.pi,(N,4))
    ids=np.repeat(np.arange(4),3)[rng.random((N,12)).argsort(1)];ids=np.concatenate([np.zeros((N,1),int),ids],1);r=np.arange(N)[:,None]
    _,x=course(rng,N);u=ACTIONS[rng.random((N,12,4)).argsort(2)];z=np.stack([rng.uniform(-.75,.75,u.shape),u],-1);noise=rng.normal(0,.12,u.shape)
    a=rng.uniform(-.75,.75,(N,13,16));target=rng.normal(0,.6,a.shape);assert not np.isin(a,x[...,0]).any() and not np.isin(a,z[...,0]).any()
    q=np.stack(np.broadcast_arrays(a[...,None],ACTIONS),-1).reshape(N,13,64,2)
    first=dict(x=x);d=dict(x=z,q=q[:,1:],target=target[:,1:]);g={}
    for k in GROUPS:
        def result(v,s):
            index=ids[:,s];law=b[r,index];y=(features(v,'poly')@law[...,:6,None])[...,0]
            if k=='wave':y+=law[...,6,None]*np.sin(omega[r,index][...,None]*v[...,0]+phase[r,index][...,None])*v[...,1]
            return y
        first[k]=result(x[:,None],slice(1))[:,0];d[k]=result(z,slice(1,None))+noise
        g[k]=np.abs(result(q,slice(None)).reshape(N,13,16,4)-target[...,None]).argmin(-1).astype('b')
    first.update(q=q[:,0],target=target[:,0])
    return first,{k:v[:,:6] for k,v in d.items()},{k:v[:,6:] for k,v in d.items()},g


def sample(model,q,t):return model.choose(q.reshape(-1,4,2)[:,0,0],t)


def run_persons(L,arm,k,d,tick,first=None,saved=None):
    obs=[];steps=[];blobs=[];start=[];checks=[]
    for i in range(N):
        if i%4==0:tick()
        if first is not None:
            model=L(first['x'][i],first[k][i],model=arm);start.append(sample(model,first['q'][i],first['target'][i]))
        else:
            model=L.restore(saved['blobs'][i].tobytes());assert model.model==arm
            checks.append(sample(model,saved['q'][i],saved['target'][i]))
        before=model.snapshot();parent=model;actions=[];routes=[]
        for j in range(6):
            model=model.visit(d['x'][i,j],d[k][i,j]);actions.append(sample(model,d['q'][i,j],d['target'][i,j]));routes.append(model.location)
        assert before==parent.snapshot();obs.append(actions);steps.append(routes);blobs.append(np.frombuffer(model.snapshot(),dtype='u1'))
    result=dict(actions=np.array(obs),idx=np.array(steps,dtype='b'),blobs=np.stack(blobs))
    if first is not None:result.update(start=np.stack(start),q=d['q'][:,-1],target=d['target'][:,-1])
    else:result['checks']=np.stack(checks)
    return result


def verify(p,k,first,d,early,late,tick):
    from experience_bank import initialize,observe,act
    from io import BytesIO
    s=initialize(p,first['x'],first[k],3);old=act(p,s,np.zeros(N,int),first['q'],first['target']);assert np.array_equal(old,early['start'])
    worst=0.
    for j in range(12):
        tick();s,r=observe(p,s,d['x'][:,j],d[k][:,j]);a=act(p,s,r,d['q'][:,j],d['target'][:,j]);v=early if j<6 else late
        assert np.array_equal(a,v['actions'][:,j%6]) and np.array_equal(r,v['idx'][:,j%6])
        if j in (5,11):
            for i,raw in enumerate(v['blobs']):
                if i%8==0:tick()
                with np.load(BytesIO(raw.tobytes()),allow_pickle=False) as f:
                    assert r[i]==f['route'][0]
                    for name,state in s.items():
                        delta=float(np.max(np.abs(state[i:i+1].astype(float)-f[name].astype(float))))
                        assert delta<=1e-9;worst=max(worst,delta)
    assert np.array_equal(late['checks'],early['actions'][:,-1])
    return worst


def negative(L,arm,first):
    from io import BytesIO
    parent=L(first['x'][0],first['poly'][0],model=arm);raw=parent.snapshot()
    with np.load(BytesIO(raw),allow_pickle=False) as f:d=dict(f)
    def altered(key,v):
        b=BytesIO();np.savez(b,**{**d,key:v});return L.restore(b.getvalue())
    tests=[lambda:altered('version',np.array('unknown')),lambda:altered('m',d['m'][...,:2,:]),lambda:altered('b',-d['b']),lambda:altered('route',np.array([1],dtype=np.int64)),lambda:altered('old',d['old']*np.nan),lambda:parent.choose([np.nan],[0]),lambda:parent.visit(first['x'][0],first['poly'][0]),lambda:parent.visit(first['x'][0,:4],[0,0,0,np.inf])]
    for test in tests:
        try:test()
        except ValueError:continue
        raise AssertionError('unexpected acceptance')
    assert raw==parent.snapshot();return len(tests)


def stats(scores):
    draw=np.random.default_rng(110201).integers(N,size=(4000,N));r={}
    def ci(v):
        a=v.mean(1);return [float(a.mean()),*np.quantile(a[draw].mean(1),[.025,.975]).tolist()]
    for arm,groups in scores.items():
        v={k:dict(start=ci(a[:,:1]),last=ci(a[:,7:]),vs_poly=ci(a[:,7:]-scores['poly'][k][:,7:])) for k,a in groups.items()}
        v['drop']=ci(groups['poly'][:,7:]-groups['wave'][:,7:]);v['passed']=bool(v['drop'][2]<.05 and all(v[k]['last'][0]>=.8 for k in GROUPS));r[arm]=v
    return r
