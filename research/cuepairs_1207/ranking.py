"""Only the loss sees both independent worlds. No change to predictions or native write."""
from types import FunctionType
import numpy as np
import objective


def penalty(z,y,Tensor):
    assert z.shape==(3,1,4) and 0<=y<4
    logits=z.v[:2,0];mask=np.arange(4)!=y
    a=logits[:,mask];m=a.max(1);exp=np.exp(a-m[:,None]);total=exp.sum(1)
    g=logits[:,y]-m-np.log(total)
    arg=np.ones((),dtype=z.v.dtype)-(g[0]-g[1]);zero=np.zeros((),dtype=z.v.dtype)
    loss=np.logaddexp(zero,arg);slope=np.exp(-np.logaddexp(zero,-arg))
    grad=np.zeros_like(z.v);grad[:2,0,y]=[-slope,slope]
    grad[:2,0,mask]=-grad[:2,0,y,None]*(exp/total[:,None])
    return Tensor(loss,(z,),lambda d:z.addgrad(d.reshape(())*grad))


def rank_task(z,y,net):
    return objective.task(z,y,net)+penalty(z,y[0,0],net.Tensor)*(1/3)


def ranked(net):
    f=objective.adapted
    return FunctionType(f.__code__,dict(f.__globals__,task=rank_task),f.__name__,f.__defaults__,f.__closure__)(net)


def check(net):
    vals=np.array([[.6,-.4,.1,.9],[-.3,.7,.1,1.4],[1.3,-.4,.9,.2]])[:,None,:]
    errors=[]
    for label in range(4):
        y=np.array([[label],[label],[2]])
        def scalar(x):
            probs=np.exp(x[:,0]);probs/=probs.sum(1,keepdims=True)
            p,q=probs[:2,label];d=np.log(p/(1-p))-np.log(q/(1-q))
            return (np.log1p(np.exp(1-d))-np.log(p)-np.log1p(-q)-np.log(probs[2,2]))/3
        z=net.Tensor(vals.copy(),track=True);loss=rank_task(z,y,net);loss.backward()
        assert abs(loss.v-scalar(vals))<1e-12
        for k in np.ndindex(vals.shape):
            shift=np.zeros_like(vals);shift[k]=1e-5
            estimate=(scalar(vals+shift)-scalar(vals-shift))/2e-5
            errors.append(float(abs(estimate-z.g[k])))
    assert len(errors)==48 and max(errors)<1e-7
    return errors
