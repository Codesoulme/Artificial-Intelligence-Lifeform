import numpy as np
from response1085 import ACTIONS,features,encode,tr
from experience_bank import initialize,observe,act
from experience_bank import encode as representation
GROUPS=('poly','wave')


def batch(rng,j,mixed):
    n=12;t=(8,4,8,12)[j];law=rng.normal(size=(n,7))/np.sqrt(6)
    omega=rng.uniform(3,7,(n,1));phase=rng.uniform(0,2*np.pi,(n,1));mask=rng.random((n,1))<.5
    u=np.repeat(ACTIONS,t//4)[rng.random((n,t)).argsort(1)]
    x=np.stack([rng.uniform(-.75,.75,(n,t)),u],-1);q=np.stack([rng.uniform(-.75,.75,(n,12)),rng.choice(ACTIONS,size=(n,12))],-1)
    def y(v):
        base=(features(v,'poly')@law[:,:6,None])[...,0]
        return base+np.sin(omega*v[...,0]+phase)*v[...,1]*law[:,6:7]*mask if mixed else base
    return np.concatenate([x,q],1),y(x)+rng.normal(0,.12 if j else 0.,(n,t)),y(q),.04 if j else .001


def objective(w,data):
    x,y,gold,ridge=data;t=y.shape[1];z,back=encode(w,x);s=z[:,:t];q=z[:,t:]
    k=s@tr(s)+ridge*np.eye(t);beta=np.linalg.solve(k,y[...,None]);m=tr(s)@beta
    err=q@m-gold[...,None];loss=.5*np.mean(err**2);dy=err/err.size;dm=tr(q)@dy
    dual=np.linalg.solve(tr(k),s@dm);dk=-dual@tr(beta)
    return loss,back(np.concatenate([beta@tr(dm)+(dk+tr(dk))@s,dy@tr(m)],1))


def train(i,mixed,tick):
    rng=np.random.default_rng(110400+i);w=[rng.normal(0,.7,(2,32)),rng.normal(0,.3,32),rng.normal(0,.2,(32,12)),rng.normal(0,.1,12)]
    directions=[rng.normal(size=a.shape) for a in w];checks=[]
    for j in range(4):
        data=batch(rng,j,mixed)
        def f(t):return objective([a+t*b for a,b in zip(w,directions)],data)[0]
        checks.append(abs((f(1e-6)-f(-1e-6))/2e-6-sum((a*b).sum() for a,b in zip(objective(w,data)[1],directions))))
    assert max(checks)<1e-6
    m=[a*0 for a in w];v=[a*0 for a in w];history=[]
    for t in range(1,1601):
        if t%5==1:tick()
        loss,grad=objective(w,batch(rng,(t-1)%4,mixed));history.append(loss)
        for j,g in enumerate(grad):
            m[j]=.9*m[j]+.1*g;v[j]=.999*v[j]+.001*g*g
            w[j]-=.003*(m[j]/(1-.9**t))/(np.sqrt(v[j]/(1-.999**t))+1e-8)
    return dict(checks=np.array(checks),history=np.array(history),**{'learned'+str(j):a for j,a in enumerate(w)})


def generate(seed,n,outside=False):
    rng=np.random.default_rng(seed);b=rng.normal(size=(n,4,7))/np.sqrt(6);omega=rng.uniform(7.5,10.5,(n,4)) if outside else rng.uniform(3,7,(n,4));phase=rng.uniform(0,2*np.pi,(n,4))
    ids=np.repeat(np.arange(4),3)[rng.random((n,12)).argsort(1)];ids=np.concatenate([np.zeros((n,1),int),ids],1);r=np.arange(n)[:,None]
    rng.normal(size=(n,7));x=np.stack([rng.uniform(-.75,.75,(n,8)),np.broadcast_to(np.repeat(ACTIONS,2),(n,8))],-1)
    u=ACTIONS[rng.random((n,12,4)).argsort(2)];z=np.stack([rng.uniform(-.75,.75,u.shape),u],-1);noise=rng.normal(0,.12,u.shape)
    a=rng.uniform(-.75,.75,(n,13,16));target=rng.normal(0,.6,a.shape);assert not np.isin(a,x[...,0]).any() and not np.isin(a,z[...,0]).any()
    q=np.stack(np.broadcast_arrays(a[...,None],ACTIONS),-1).reshape(n,13,64,2)
    first=dict(x=x);d=dict(x=z,q=q[:,1:],target=target[:,1:]);g=dict(ids=ids[:,1:])
    for k in GROUPS:
        def result(v,s):
            index=ids[:,s];law=b[r,index];y=(features(v,'poly')@law[...,:6,None])[...,0]
            if k=='wave':y+=law[...,6,None]*np.sin(omega[r,index][...,None]*v[...,0]+phase[r,index][...,None])*v[...,1]
            return y
        first[k]=result(x[:,None],slice(1))[:,0];d[k]=result(z,slice(1,None))+noise
        cost=np.abs(result(q,slice(None)).reshape(n,13,16,4)-target[...,None]);g[k]=cost.argmin(-1).astype('b')
        g[k+'wide']=np.diff(np.sort(cost,axis=-1)[...,:2],axis=-1)[...,0]>.05
    first.update(q=q[:,0],target=target[:,0]);return first,d,g


def predict(p,first,d,k,tick,ids=None):
    n=len(first['x']);s=initialize(p,first['x'],first[k],3);a=[act(p,s,np.zeros(n,int),first['q'],first['target'])];routes=[]
    for j in range(12):
        tick();x=d['x'][:,j];y=d[k][:,j]
        if ids is None:s,r=observe(p,s,x,y)
        else:
            r=ids[:,j];v=np.flatnonzero(r);dest=r[v]-1;z=representation(p,x)[v];b=s['b'][v,dest];m=s['m'][v,dest]
            gain=tr(np.linalg.solve(np.eye(4)+z@b@tr(z),z@b));bb=b-gain@z@b
            s['b'][v,dest]=(bb+tr(bb))*.5;s['m'][v,dest]=m+gain@(y[v,:,None]-z@m);s['used'][v,dest]=True
        a.append(act(p,s,r,d['q'][:,j],d['target'][:,j]));routes.append(r)
    return np.stack(a,1),np.stack(routes,1).astype('b')


def measure(out,g):
    n=len(g['ids']);draw=np.random.default_rng(110499).integers(n,size=(4000,n))
    def ci(v):
        a=v[:,7:].mean((1,2));return [float(a.mean()),*np.quantile(a[draw].mean(1),[.025,.975]).tolist()]
    stats={}
    for k in GROUPS:
        raw=[out[str(j)+k]==g[k] for j in (0,1)];known=[out[str(j)+k+'ref']==g[k] for j in (0,1)];wide=g[k+'wide'][:,7:]
        stats[k]=dict(raw=[ci(a) for a in raw],known=[ci(a) for a in known],wide_count=int(wide.sum()),wide=[float(a[:,7:][wide].mean()) for a in raw],curves=[a.mean((0,2)).tolist() for a in raw],gain=ci(raw[1].astype(float)-raw[0]),gap=ci(known[1].astype(float)-raw[1]))
    return dict(passed=stats['wave']['gain'][1]>.05 and stats['poly']['gain'][1]>-.05,absolute=all(v['raw'][1][0]>=.8 for v in stats.values()),stats=stats)
