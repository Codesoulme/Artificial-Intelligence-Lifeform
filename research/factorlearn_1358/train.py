"""A four-pass differentiable update over shared binary transition variables."""
from pathlib import Path
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from questionvalue_1356.train import (SEEDS,read,save,digest,scenes,pool,paths,local,
                                    policy,teacher,answer,matrix)
from reader_1269.train import archive
MAIN='trained'
PROBS=('prior','local','one','fixed',MAIN)
ARMS=PROBS+('legacy','random','balance')
INIT=np.array([1.,1.,1.,1.,.1,.1,.1])
FIXED=np.array([1.,1.,1.,1.,0.,0.,0.])


def train():
    return dict(seeds=[3761580,4761580],test=5761580,steps=300,train=[p for p in range(64)
        if len({(p>>j)&3 for j in (0,2,4)})<3])


def tensors(bank,size):
    s=np.zeros((len(bank),2,4,2*size))
    for i,q in enumerate(bank):
        for y in [0,1]:
            for r,edges in enumerate(paths(q,y)):
                for j,value in edges.items():
                    s[i,y,r,j]=2*value-1
    return s


def terms(s,p):
    # Absent variables contribute one. Padding rows contribute zero.
    x=1-.5*abs(s)+s*(p[...,None,:]-.5)
    mass=np.prod(x,axis=-1)*np.any(s,axis=-1)
    return x,mass


def logistic(z):
    return 1/(1+np.exp(-np.clip(z,-24.,24.)))


def predict(param,h,q,rounds=4,target=None):
    prev=np.zeros_like(h[:,:,0,:])
    cache=[]
    for t in range(rounds):
        p=logistic(prev.sum(1,keepdims=True)-prev)
        x,mass=terms(h,p)
        partial=mass[...,None]/x
        a=(partial*(h>=0)).sum(2)+.01
        b=(partial*(h<=0)).sum(2)+.01
        raw=np.log(a/b)
        if target is not None:
            cache.append((prev,p,partial,x,a,b,raw))
        prev=param[t]*raw+(param[t+3]*prev if t else 0.)
    final=logistic(prev.sum(1,keepdims=True))
    x,mass=terms(q,final)
    prob=mass.sum(2)
    if target is None:
        return prob
    loss=float(np.mean((prob-target)**2))
    back=(2*(prob-target)/prob.size)[...,None,None]*mass[...,None]*q/x
    grad=np.zeros(7)
    d=back.sum((1,2))[:,None,:]*final*(1-final)
    d*=abs(prev.sum(1,keepdims=True))<24
    d=np.broadcast_to(d,prev.shape)
    for t in reversed(range(rounds)):
        old,p,partial,x,a,b,raw=cache[t]
        grad[t]=(d*raw).sum()
        if not t:
            break
        grad[t+3]=(d*old).sum()
        incoming=d*param[t]
        r=partial*((incoming/a)[:,:,None,:]*(h>=0)-(incoming/b)[:,:,None,:]*(h<=0))
        # Each conditional product excludes its own input coordinate.
        dp=(((r.sum(-1,keepdims=True)-r)*h)/x).sum(2)
        dz=dp*p*(1-p)*(abs(old.sum(1,keepdims=True)-old)<24)
        d=dz.sum(1,keepdims=True)-dz+param[t+3]*d
    return loss,grad


def dataset(u,cfg,bank,enc):
    hist=np.zeros((1280,5,4,6))
    queries=[]
    targets=[]
    for n,(p,ids,menus,_) in enumerate(scenes(u,cfg,3,True)):
        answers=[teacher(p,bank[i]) for i in ids]
        hist[n,:len(ids)]=enc[ids,answers]
        queries.append(menus[0])
        targets.append([teacher(p,bank[i]) for i in menus[0]])
    return hist,enc[np.array(queries),1],np.asarray(targets,float)


def fit(u,cfg):
    bank=pool(3)
    h,q,y=dataset(u,cfg,bank,tensors(bank,3))
    param=INIT.copy()
    rng=np.random.default_rng(u+1)
    def loss(w,ix):
        return predict(w,h[ix],q[ix],target=y[ix])
    def check(w):
        ix=slice(0,64)
        diffs=[]
        grad=loss(w,ix)[1]
        for v,g in zip(np.eye(7)*1e-5,grad):
            diffs.append(float(abs((loss(w+v,ix)[0]-loss(w-v,ix)[0])/2e-5-g)))
        assert max(diffs)<1e-7
        return dict(error=diffs,analytic=grad.tolist())
    def risk(w):
        return float(np.mean([np.mean((predict(w,h[i:i+64],q[i:i+64])-y[i:i+64])**2)
                              for i in range(0,len(y),64)]))
    start=check(param)
    m=np.zeros_like(param)
    v=np.zeros_like(param)
    for step in range(1,cfg['steps']+1):
        _,grad=loss(param,rng.integers(0,len(y),size=64))
        m=.9*m+.1*grad
        v=.999*v+.001*grad**2
        param-=.02*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1e-8)
        param[:4]=np.clip(param[:4],.1,2.)
        param[4:]=np.clip(param[4:],0.,.8)
    return dict(params=param.tolist(),initial=risk(INIT),final=risk(param),fixed=risk(FIXED),
                gradient=[start,check(param)])


def forecast(mode,params,bank,enc,ids,ys,menu,size):
    h=enc[ids,ys][None]
    q=enc[menu,1][None]
    if mode=='local':
        _,options=local([bank[i] for i in ids],ys,size)
        prob=terms(q,np.array([[list(map(np.mean,options))]]))[1].sum(2)[0]
    else:
        prob=predict(params if mode==MAIN else FIXED,h,q,dict(prior=0,one=1).get(mode,4))[0]
    return np.rint(1e6*prob).astype(int).tolist()


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    before=time.perf_counter_ns()
    result=train()
    duration=time.perf_counter_ns()-before
    if len(sys.argv)==1:
        assert result==read(ROOT/'results/fit.json')
    else:
        save(Path(sys.argv[1]),'fit.json',result)
        save(Path(sys.argv[1]),'fit-time.json',dict(ns=duration))
    print('Locked split',len(result))
