import numpy as np
from response1085 import features,tr
from curriculum1104 import predict
FREQ=np.arange(3,8,dtype=float)
PRIOR=np.array([.5,.1,.1,.1,.1,.1])
CASES=('poly','wave','outside')


def basis(x,mixture):
    a=features(x,'poly')/np.sqrt(6);angle=x[...,0,None]*FREQ
    v=x[...,1,None,None]*np.stack([np.sin(angle),np.cos(angle)],-1)/np.sqrt(12)
    if not mixture:return np.concatenate([a,np.sqrt(.1)*v.reshape(*a.shape[:-1],10)],-1)[:,None]
    aa=np.broadcast_to(a[:,None],(len(x),6,*a.shape[1:]))
    vv=np.concatenate([np.zeros_like(v[:,:,:1]),v],2).swapaxes(1,2)
    return np.concatenate([aa,vv],-1)


def normalize(log):
    a=log.max(-1,keepdims=True);b=a+np.log(np.exp(log-a).sum(-1,keepdims=True));return log-b,b[...,0]


def posterior(x,y,m,b,log,var):
    s=var*np.eye(x.shape[-2])+x@b@tr(x);err=y-x@m
    sign,ld=np.linalg.slogdet(s);assert (sign>0).all()
    solved=np.linalg.solve(s,np.concatenate([err,x@b],-1));g=tr(solved[...,1:]);next_b=b-g@x@b
    weight,total=normalize(log-.5*(ld+(tr(err)@solved[...,:1])[...,0,0]))
    return m+g@err,.5*(next_b+tr(next_b)),weight,total


def train(first,d,k,mix,tick):
    n=len(first['x']);r=np.arange(n);xx=basis(first['x'],mix);count=xx.shape[1];w=xx.shape[-1]
    prior=np.log(PRIOR) if mix else np.zeros(1)
    a,c,l,_=posterior(xx,first[k][:,None,:,None],np.zeros((w,1)),np.eye(w),prior,.001)
    m=np.zeros((n,4,count,w,1));b=np.broadcast_to(np.eye(w),(n,4,count,w,w)).copy();log=np.broadcast_to(prior,(n,4,count)).copy();used=np.zeros((n,4),bool)
    m[:,0]=a;b[:,0]=c;log[:,0]=l;used[:,0]=True
    path=[(m[:,0,...,0]*np.exp(log[:,0,:,None])).copy()];routes=[]
    for j in range(12):
        tick();x=basis(d['x'][:,j],mix)[:,None];y=d[k][:,j,None,None,:,None]
        mm,bb,ll,score=posterior(x,y,m,b,log,.12**2)
        score[:,1:]=np.where(used[:,:-1],score[:,1:],-np.inf);idx=score.argmax(1);u=r[idx!=0];v=idx[u]
        for old,new in ((m,mm),(b,bb),(log,ll)):old[u,v]=new[u,v]
        used[u,v]=True;routes.append(idx);path.append(m[r,idx,...,0]*np.exp(log[r,idx,:,None]))
    assert np.allclose(np.exp(log).sum(-1),1.)
    return np.stack(path,1),np.stack(routes,1).astype('b'),sum(v.nbytes for v in (m,b,log,used))//n


def readout(path,first,d,mix,tick):
    out=[]
    for j in range(13):
        tick();q,t=(first['q'],first['target']) if j==0 else (d['q'][:,j-1],d['target'][:,j-1]);x=basis(q,mix)
        value=(x@path[:,j,:,:,None]).sum(1).reshape(len(q),16,4)
        out.append(np.abs(value-t[...,None]).argmin(-1).astype('b'))
    return np.stack(out,1)


def measure(out,g):
    n=len(g['poly']);draw=np.random.default_rng(110599).integers(n,size=(4000,n));stats={}
    def ci(v):
        a=v[:,7:].mean((1,2));return [float(a.mean()),*np.quantile(a[draw].mean(1),[.025,.975]).tolist()]
    for k in CASES:
        hit={m:(out[m+k]==g[k]).astype(float) for m in ('average','posterior','net0','net1','net2')}
        stats[k]=dict(late={m:ci(a) for m,a in hit.items()},gain={m:ci(hit['posterior']-a) for m,a in hit.items() if m!='posterior'},start={m:float(a[:,0].mean()) for m,a in hit.items()})
    return dict(stats=stats,passed=bool(min(a[1] for a in stats['wave']['gain'].values())>0 and stats['poly']['gain']['average'][1]>-.05),absolute=all(stats[k]['late']['posterior'][0]>=.8 for k in ('poly','wave')))
