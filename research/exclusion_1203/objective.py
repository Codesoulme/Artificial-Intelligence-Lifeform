"""T1203. Change only the training objective in a private function namespace."""
from types import FunctionType
import numpy as np


def forbidden(z,y,Tensor):
    # -log(1-softmax(z)[y]) = log(1+exp(z_y-logsumexp(z_others))).
    assert z.shape==(4,) and 0<=y<4
    other=np.arange(4)!=y
    a=z.v[other]
    m=a.max()
    weights=np.exp(a-m)
    total=weights.sum()
    gap=z.v[y]-m-np.log(total)
    zero=np.zeros((),dtype=z.v.dtype)
    value=np.logaddexp(zero,gap)
    grad=np.zeros_like(z.v)
    grad[y]=np.exp(-np.logaddexp(zero,-gap))
    grad[other]=-grad[y]*(weights/total)
    return Tensor(value,(z,),lambda g:z.addgrad(g.reshape(())*grad))


def task(z,labels,net):
    assert z.shape==(3,1,4) and labels.shape==(3,1)
    assert labels[0,0]==labels[1,0]
    known=net.cross(z[::2],labels[::2])
    negative=forbidden(z[1,0],labels[1,0],net.Tensor)
    return (known*2+negative)*(1/3)


def adapted(net):
    # The native function calls cross twice for reconstruction, then once
    # for the task, then for the source. Keep the module globals untouched.
    def run(*args,**kwargs):
        calls=[]
        def loss(z,y):
            calls.append(z.shape)
            return task(z,y,net) if len(calls)==3 else net.cross(z,y)
        f=net.forward
        local=FunctionType(f.__code__,dict(f.__globals__,cross=loss),f.__name__,f.__defaults__,f.__closure__)
        local.__kwdefaults__=f.__kwdefaults__
        output=local(*args,**kwargs)
        assert calls==[(3,1,4)]*3+[(3,1,2)]
        return output
    return run


def gradient_check(net):
    values=np.array([[.3,-.6,.5,.7],[1.1,.3,-.6,-.1],[-.5,1.3,.9,.2]])[:,None,:]
    labels=np.array([[1],[1],[2]])
    x=net.Tensor(values.copy(),track=True)
    obj=task(x,labels,net);obj.backward()
    def scalar(z):
        p=np.exp(z);p/=p.sum(-1,keepdims=True)
        return -np.log([p[0,0,1],1-p[1,0,1],p[2,0,2]]).mean()
    assert abs(scalar(values)-obj.v)<1e-12
    delta=1e-5;errs=[]
    for i in np.ndindex(values.shape):
        shift=np.zeros_like(values);shift[i]=delta
        estimate=(scalar(values+shift)-scalar(values-shift))/(2*delta)
        errs.append(float(abs(estimate-x.g[i])))
    assert max(errs)<=1e-7
    return errs
