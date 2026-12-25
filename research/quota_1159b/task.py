from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from guard import *
def locked():
    require('prepare')
    for name,d in data('lock.json').items():assert meter.sha(H/name)==d

def save(n,**kw):
    import numpy as np
    assert all(v.dtype.kind=='U' or np.isfinite(v).all() for v in kw.values())
    with (D/(n+'.npz')).open('xb') as f:np.savez(f,**kw)
    return [n+'.npz']

def load(n):
    import numpy as np
    with np.load(D/(n+'.npz'),allow_pickle=False) as z:return dict(z)

def previous(folder,phase,name):
    import numpy as np
    d=R/folder/'evidence';r=read(d/(phase+'.receipt'));assert not r['error'] and r['outputs'][name]==meter.sha(d/name)
    if name.endswith('json'):return read(d/name)
    with np.load(d/name,allow_pickle=False) as z:return dict(z)


NAMES=('independent','temporary','joint','echo')
METHODS=('full','nosource','notime')

def world(seed,n,kind,paired=True,shift=False):
    import numpy as np
    rng=np.random.default_rng(seed);t=80;d=8;shape=(n,t,d);r=np.arange(n);y=np.empty(shape,int);y[:,0]=rng.integers(4,size=(n,d));rate=rng.uniform(.025,.23,(n,1));ttl=np.zeros((n,d),int);period=rng.integers(4,12,(n,1))
    for j in range(1,t):
        delta=rng.integers(1,4,(n,d));change=rng.random((n,d))<rate
        if kind==1 and not paired:
            start=change&(ttl==0);ttl=np.where(start,rng.integers(2,9,(n,d)),ttl);y[:,j]=np.where(start,(y[:,0]+delta)%4,np.where(ttl>0,y[:,j-1],y[:,0]));ttl=np.maximum(ttl-1,0)
        elif kind==2 and not paired:y[:,j]=(y[:,j-1]+(j%period==0)*rng.integers(1,4,(n,1)))%4
        else:y[:,j]=(y[:,j-1]+delta*change)%4
    rank=rng.random((n,3)).argsort(1);quality=np.array([.98,.77,.34])[rank];probs=np.broadcast_to(quality[:,None,None,:],shape+(3,)).copy()
    if kind==3 or (paired and kind==1):probs[:,28 if shift else 40:]=np.array([.98,.77,.34])[2-rank][:,None,None,:]
    now=np.arange(t)[None,:,None,None];age=np.minimum(now,rng.choice(7,size=probs.shape,p=[.42,.21,.13,.09,.07,.05,.03]));at=now-age
    value=y[r[:,None,None,None],at,np.arange(8)[None,None,:,None]];reports=(value+(rng.random(value.shape)>probs)*rng.integers(1,4,value.shape))%4
    if paired or kind==3:echo=rng.random(shape)<(.8 if shift else .65)
    if kind==3 or (paired and kind==2):
        dest,src=(1,2) if shift else (2,0)
        for a in (reports,at):a[:,:,:,dest]=np.where(echo,a[:,:,:,src],a[:,:,:,dest])
    who=rng.integers(8,size=(n,t));due=np.arange(t)[None,:]+rng.integers(2,6,(n,t));ans=y[r[:,None],np.arange(t),who];return dict(initial=y[:,0].copy(),reports=reports,at=at,who=who,due=due,ans=ans),y

def features(s,limit=80,decay=.92):
    import numpy as np
    n=len(s['initial']);r=np.arange(n);last=s['initial'].copy();stamp=np.zeros_like(last);ok=np.zeros((n,3));num=ok.copy();eye=np.eye(s.get('classes',4),dtype='f');out=[];baselines=[];trust=[];stale=0
    for j in range(limit):
        ok*=decay;num*=decay
        for lag in range(5,1,-1):
            t=j-lag
            if t<0:continue
            ix=np.flatnonzero(s['due'][:,t]==j);pos=s['who'][ix,t];ans=s['ans'][ix,t];fresh=t>=stamp[ix,pos];stale+=int((~fresh).sum());last[ix[fresh],pos[fresh]]=ans[fresh];stamp[ix[fresh],pos[fresh]]=t
            for k in range(t,j+1):
                match=s['at'][ix,k,pos]==t;num[ix]+=match;ok[ix]+=match&(s['reports'][ix,k,pos]==ans[:,None])
        q=(ok+1)/(num+2);trust.append(q.copy());age=j-s['at'][:,j];v=eye[s['reports'][:,j]];old=eye[last];elapsed=j-stamp;items=[old,old*np.minimum(elapsed[:,:,None]/12,1)]
        for mask in (age==0,age==1,(age>=2)&(age<=3),age>=4):
            parts=v*mask[:,:,:,None];items.extend([parts.sum(2),(parts*q[:,None,:,None]).sum(2),(parts*(q[:,None,:,None]**2)).sum(2)])
        out.append(np.stack(items,3).astype('f'));votes=(v*(age==age.min(2,keepdims=True))[:,:,:,None]).sum(2);baselines.append(np.stack((last.copy(),votes.argmax(2)),2))
    return np.stack(out,1),np.stack(baselines,1),np.stack(trust,1),stale

def transform(x,name):
    import numpy as np
    if name=='nosource':return x[...,[0,1,2,5,8,11]]
    if name=='notime':return np.concatenate([x[...,:1],x[...,2:].reshape(*x.shape[:-1],4,3).sum(-2)],axis=-1)
    return x

def net(x,w,y=None):
    import numpy as np
    a,b,c=w;h=np.tanh(x@a+b);z=h@c;p=np.exp(z-z.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
    if y is None:return p
    i=np.arange(len(y));loss=-np.log(p[i,y]).mean();p[i,y]-=1;p/=len(y);d=p[:,:,None]*c*(1-h*h);return loss,[x.reshape(-1,x.shape[-1]).T@d.reshape(-1,len(b)),d.sum((0,1)),(h*p[:,:,None]).sum((0,1))]

def fit(x,y,seed):
    import numpy as np
    rng=np.random.default_rng(seed);w=[rng.normal(0,.4,(x.shape[-1],16)),np.zeros(16),rng.normal(0,.25,16)];m=[a*0 for a in w];v=[a*0 for a in w];k=0;trace=[];probe=[rng.normal(size=a.shape) for a in w];eps=1.e-6
    def f(d):return net(x[:40],[a+b*d for a,b in zip(w,probe)],y[:40])[0]
    assert abs((f(eps)-f(-eps))/(2*eps)-sum((a*b).sum() for a,b in zip(net(x[:40],w,y[:40])[1],probe)))<1.e-6
    for epoch in range(18):
        losses=[]
        for ids in np.array_split(rng.permutation(len(y)),80):
            k+=1;loss,g=net(x[ids],w,y[ids]);losses.append(loss)
            for i in range(3):
                m[i]=.9*m[i]+.1*g[i];v[i]=.999*v[i]+.001*g[i]**2;w[i]-=.012*(m[i]/(1-.9**k))/(np.sqrt(v[i]/(1-.999**k))+1.e-8)
        trace.append(np.mean(losses))
    return w,np.array(trace)

def predict(x,w,name):
    import numpy as np
    a=transform(x,name);weights=[w[name+k] for k in 'abc'];return np.concatenate([net(b,weights) for b in np.array_split(a.reshape(-1,4,a.shape[-1]),16)]).reshape(*x.shape[:-1])

def augmented(s,limit=80):
    import numpy as np
    x,_,slow,_=features(s,limit)
    fast=features(s,limit,.55)[2]
    v=s['reports'][:,:limit]
    at=s['at'][:,:limit]
    n=len(v)
    same=(v[...,None]==v[...,None,:])&(at[...,None]==at[...,None,:])
    pair=np.zeros((n,3,3))
    history=[]
    for j in range(limit):
        pair=.8*pair+.2*same[:,j].mean(1)
        history.append((pair*(1-np.eye(3))).max(2))
    corr=np.stack(history,1)[:,:,None,:]
    hot=np.eye(s.get('classes',4))[v]
    repeat=same.sum(4)
    latest=at==at.max(3,keepdims=True)
    recent=fast[:,:,None,:]
    extra=[]
    for weight in (latest,latest*recent,recent,latest*(recent-slow[:,:,None,:]),
                   1/repeat,latest/repeat,latest*recent/repeat,corr,latest*corr):
        extra.append((hot*weight[...,None]).sum(3).astype('f'))
    return np.concatenate([x,np.stack(extra,-1)],axis=-1)

def estimates(x,w):
    import numpy as np
    return np.stack([[predict(x[...,:width],w,f'm{j}{k}') for k in range(3)] for j,width in enumerate((14,23))])
