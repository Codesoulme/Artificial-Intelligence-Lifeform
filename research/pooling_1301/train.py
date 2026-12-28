"""Controlled change to candidate pooling. Only response labels train the scorer."""
from pathlib import Path
import random
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from setnet_1300.train import (read,save,digest,SEEDS,objects,features,episodes,task,truth,
                               map_to,fit_model as fit_mean,forward as mean_forward)

MAIN='net'
METHODS=(MAIN,'meanFreq','meanCount','attFreq','enum','direct','personal','force','blind','inverse')


def train():
    prior=ROOT.parent/'setnet_1300/results'
    assert read(prior/'records.json')['fit.json']==digest(prior/'fit.json')
    fit=read(prior/'fit.json')
    rng=random.Random(51301)
    tasks=[]
    for _ in range(48):
        t=task(rng,8)
        codes=objects(8)+[t['new']]
        t['order']=[rng.sample(codes,len(codes)) for _ in range(3)]
        tasks.append(t)
    fit['8']=tasks
    return fit


def counts(x,w):
    z=x.copy()
    z[:,:,1:4]*=w/4
    z[:,:,0]=1-z[:,:,1:4].sum(2)
    return z


def forward(x,p,weights):
    a,b,c,d,e=weights
    h=np.tanh(x@a)
    r=x[:,:,[0,1,2,3,5]]
    t=np.tanh(r@d)
    logits=t@e
    coef=np.exp(logits-logits.max(1,keepdims=True))
    coef/=coef.sum(1,keepdims=True)
    pool=(h*coef[:,:,None]).sum(1)
    u=np.concatenate([pool,p],axis=1)
    z=np.tanh(u@b)
    prob=1/(1+np.exp(-(z@c)))
    return prob,(h,r,t,coef,pool,u,z)


def gradients(x,p,y,weights):
    prob,(h,r,t,coef,pool,u,z)=forward(x,p,weights)
    a,b,c,d,e=weights
    diff=(prob-y)/len(y)
    dz=diff[:,None]*c*(1-z*z)
    du=(dz@b.T)[:,:24]
    dh=coef[:,:,None]*du[:,None,:]*(1-h*h)
    dl=coef*((h-pool[:,None,:])*du[:,None,:]).sum(2)
    dt=dl[:,:,None]*e*(1-t*t)
    grads=[x.reshape(-1,6).T@dh.reshape(-1,24),u.T@dz,z.T@diff,
           r.reshape(-1,5).T@dt.reshape(-1,24),t.reshape(-1,24).T@dl.ravel()]
    return prob,grads


def finite(x,p,y,weights):
    prob,grad=gradients(x,p,y,weights)
    def loss():
        q=forward(x,p,weights)[0]
        return -np.mean(np.log(np.where(y,q,1-q)))
    errors=[]
    for i,w in enumerate(weights):
        j=np.unravel_index(np.abs(grad[i]).argmax(),w.shape)
        old=w[j]
        w[j]=old+1e-5
        hi=loss()
        w[j]=old-1e-5
        lo=loss()
        w[j]=old
        errors.append(float(abs((hi-lo)/2e-5-grad[i][j])))
    assert max(errors)<1e-6
    return errors


def fit_model(seed):
    x,p,y=episodes()
    assert np.array_equal(x,counts(x,4))
    rng=np.random.default_rng(seed)
    weights=[rng.normal(0,.25,size=s) for s in [(6,24),(27,24),(24,)]]
    weights.extend([np.random.default_rng(seed+1).normal(0,.25,size=(5,24)),np.zeros(24)])
    avg=[np.zeros_like(w) for w in weights]
    sq=[np.zeros_like(w) for w in weights]
    trace=[]
    for i in range(1,1401):
        k=rng.integers(0,len(y),128)
        prob,grads=gradients(x[k],p[k],y[k],weights)
        for j,grad in enumerate(grads):
            avg[j]=.9*avg[j]+.1*grad
            sq[j]=.999*sq[j]+.001*grad**2
            weights[j]-=.006*(avg[j]/(1-.9**i))/(np.sqrt(sq[j]/(1-.999**i))+1e-8)
        if i in (1,100,500,1400):
            trace.append([i,float(-np.mean(np.log(np.where(y[k],prob,1-prob))))])
        if i==100:
            errors=finite(x[:32],p[:32],y[:32],weights)
    return weights,dict(loss=trace,errors=errors)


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
    print('Locked write decisions',len(result))
