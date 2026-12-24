import numpy as np
ACTIONS=np.linspace(-1,1,4)
GROUPS=('inside','outside','changed')
METHODS=('learned','random','linear','poly','exact','nearest','reset','swap')


def features(x,kind):
    a,b=x[...,0],x[...,1];raw=(np.ones_like(a),a,b)
    return np.stack(raw if kind=='linear' else (*raw,a*b,a*a,b*b),axis=-1)


def outcomes(x,law,changed=False):
    y=(features(x,'poly')@law[:,:6,None])[...,0]
    if changed:y+=law[:,6,None]*np.sin(4*x[...,0])*x[...,1]
    return y


def course(rng,n):
    law=rng.standard_normal((n,7))/np.sqrt(6)
    x=np.stack([rng.uniform(-.75,.75,(n,8)),np.broadcast_to(np.repeat(ACTIONS,2),(n,8))],axis=-1)
    return law,x


def make():
    rng=np.random.default_rng(108500);n=512;law,x=course(rng,n)
    inside=rng.uniform(-.75,.75,(n,32));outside=rng.uniform(.85,1.25,(n,32))*rng.choice([-1,1],size=(n,32))
    target=rng.normal(0,.6,size=(n,32));d=dict(x=x,standard=outcomes(x,law),changed=outcomes(x,law,True));test=dict(target=target);gold={}
    for k in GROUPS:
        a=outside if k=='outside' else inside
        assert np.all(a[:,:,None]!=x[:,None,:,0])
        q=np.stack(np.broadcast_arrays(a[...,None],ACTIONS),axis=-1).reshape(n,128,2)
        test[k]=q;gold[k]=outcomes(q,law,k=='changed').reshape(n,32,4)
    return d,test,gold


def tr(x):return x.swapaxes(-1,-2)


def write(s,y):
    k=s@tr(s)+.001*np.eye(8,dtype=s.dtype)
    beta=np.linalg.solve(k,y[...,None])
    return tr(s)@beta,k,beta


def encode(w,x):
    a,b,c,d=w;h=np.tanh(x@a+b);z=np.tanh(h@c+d)
    def back(dz):
        dv=dz*(1-z*z);dh=(dv@c.T)*(1-h*h)
        return [x.reshape(-1,2).T@dh.reshape(-1,32),dh.sum((0,1)),h.reshape(-1,32).T@dv.reshape(-1,12),dv.sum((0,1))]
    return z,back


def batch(rng):
    law,x=course(rng,12);q=np.stack([rng.uniform(-.75,.75,(12,12)),rng.choice(ACTIONS,size=(12,12))],axis=-1)
    return np.concatenate([x,q],axis=1),outcomes(x,law),outcomes(q,law)


def objective(w,data):
    x,y,gold=data;z,back=encode(w,x);s,q=z[:,:8],z[:,8:]
    m,k,beta=write(s,y);err=q@m-gold[...,None];loss=.5*np.mean(err**2)
    dp=err/err.size;dm=tr(q)@dp;dual=np.linalg.solve(tr(k),s@dm);dk=-dual@tr(beta)
    ds=beta@tr(dm)+(dk+tr(dk))@s
    return loss,back(np.concatenate((ds,dp@tr(m)),axis=1))


def train(seed,tick):
    rng=np.random.default_rng(seed);w=[rng.normal(0,.7,(2,32)),rng.normal(0,.3,32),rng.normal(0,.2,(32,12)),rng.normal(0,.1,12)]
    init=[v.copy() for v in w];data=batch(rng);directions=[rng.normal(size=a.shape) for a in w]
    def f(t):return objective([v+t*u for v,u in zip(w,directions)],data)[0]
    diff=abs((f(1e-6)-f(-1e-6))/2e-6-sum((a*b).sum() for a,b in zip(objective(w,data)[1],directions)))
    assert diff<1e-6
    m=[v*0 for v in w];v=[a*0 for a in w];hist=[]
    for t in range(1,1501):
        if t%5==1:tick()
        loss,grad=objective(w,batch(rng));hist.append(loss)
        for j,g in enumerate(grad):
            m[j]=.9*m[j]+.1*g;v[j]=.999*v[j]+.001*g*g
            w[j]-=.003*(m[j]/(1-.9**t))/(np.sqrt(v[j]/(1-.999**t))+1e-8)
    return dict(check=np.array(diff),history=np.array(hist),**{'learned'+str(j):a for j,a in enumerate(w)},**{'random'+str(j):a for j,a in enumerate(init)})


def representation(p,x,k):
    if k in ('linear','poly','exact'):return features(x,k)
    w=[p[k+str(j)] for j in range(4)]
    return np.concatenate([encode(w,part)[0] for part in np.array_split(x,16)])


def personal(p,d,tick):
    result={}
    for k in METHODS[:5]:
        tick();s=representation(p,d['x'],k)
        for a in ('standard','changed'):
            y=d[a]
            if k=='exact':m=np.stack([np.linalg.lstsq(u,b,rcond=None)[0] for u,b in zip(s,y)])[...,None]
            else:m=write(s,y)[0]
            result[k+a]=m
    return result


def readout(p,state,test,tick):
    out={}
    for a in GROUPS:
        label='changed' if a=='changed' else 'standard';q=test[a];n=len(q)
        for k in METHODS[:5]:
            tick();z=representation(p,q,k);m=state[k+label]
            out[a+k]=(z@m).reshape(n,32,4)
            if k=='learned':
                out[a+'swap']=(z@m[np.arange(n)^1]).reshape(n,32,4)
                out[a+'reset']=np.zeros((n,32,4))
    return out


def nearest(d,test):
    out={}
    for a in GROUPS:
        q=test[a];x=d['x'];n=len(x);y=d['changed' if a=='changed' else 'standard']
        dist=np.abs(q[:,:,None,0]-x[:,None,:,0]);idx=np.where(q[:,:,None,1]==x[:,None,:,1],dist,np.inf).argmin(2)
        out[a+'nearest']=y[np.arange(n)[:,None],idx].reshape(n,32,4)
    return out
