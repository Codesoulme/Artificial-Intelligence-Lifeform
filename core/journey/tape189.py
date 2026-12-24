"""Small reverse-mode tensor tape for the local FP32/FP64 SPORA experiments."""
import numpy as np

class Tensor:
    __array_priority__=1000
    def __init__(self,value,parents=(),back=None,track=False):
        self.v=np.asarray(value);self.g=None;self.on=track or any(p.on for p in parents)
        self.parents=parents if self.on else ();self.back=back if self.on else None
    @property
    def shape(self):return self.v.shape
    def addgrad(self,g):
        if not self.on:return
        if g.shape!=self.shape:
            extra=g.ndim-self.v.ndim
            axes=tuple(range(extra))+tuple(i+extra for i,n in enumerate(self.shape) if n==1 and g.shape[i+extra]!=1)
            g=g.sum(axis=axes,keepdims=True).reshape(self.shape)
        if self.g is None:self.g=g.copy()
        else:self.g+=g
    def __add__(self,x):
        b=wrap(x,self.v.dtype);return Tensor(self.v+b.v,(self,b),lambda g:(self.addgrad(g),b.addgrad(g)))
    __radd__=__add__
    def __neg__(self):return self*(-1.)
    def __sub__(self,x):return self+(-x)
    def __rsub__(self,x):return (-self)+x
    def __mul__(self,x):
        b=wrap(x,self.v.dtype)
        def back(g):
            if self.on:self.addgrad(g*b.v)
            if b.on:b.addgrad(g*self.v)
        return Tensor(self.v*b.v,(self,b),back)
    __rmul__=__mul__
    def __matmul__(self,x):
        b=wrap(x,self.v.dtype)
        def back(g):
            if self.on:self.addgrad(g@b.v.swapaxes(-1,-2))
            if b.on:b.addgrad(self.v.swapaxes(-1,-2)@g)
        return Tensor(self.v@b.v,(self,b),back)
    def swap(self,a=-1,b=-2):return Tensor(self.v.swapaxes(a,b),(self,),lambda g:self.addgrad(g.swapaxes(a,b)))
    def reshape(self,*s):return Tensor(self.v.reshape(*s),(self,),lambda g:self.addgrad(g.reshape(self.shape)))
    def __getitem__(self,i):
        def back(g):
            if self.g is None:self.g=np.zeros_like(self.v)
            if isinstance(i,np.ndarray):np.add.at(self.g,i,g)
            else:self.g[i]+=g
        return Tensor(self.v[i],(self,),back)
    def sum(self,axis=None):
        out=self.v.sum(axis=axis,keepdims=True)
        return Tensor(out,(self,),lambda g:self.addgrad(np.broadcast_to(g,self.shape)))
    def mean(self,axis=None):return self.sum(axis)*(1./(self.v.size if axis is None else self.shape[axis]))
    def square(self):return self*self
    def rsqrt(self):
        v=1/np.sqrt(self.v);return Tensor(v,(self,),lambda g:self.addgrad(-.5*g*v**3))
    def tanh(self):
        v=np.tanh(self.v);return Tensor(v,(self,),lambda g:self.addgrad(g*(1-v*v)))
    def log(self):return Tensor(np.log(self.v),(self,),lambda g:self.addgrad(g/self.v))
    def softmax(self):
        v=np.exp(self.v-self.v.max(-1,keepdims=True));v/=v.sum(-1,keepdims=True)
        return Tensor(v,(self,),lambda g:self.addgrad(v*(g-(g*v).sum(-1,keepdims=True))))
    def backward(self,tick=lambda:None):
        assert self.v.size==1 and self.on
        order=[];seen=set();stack=[(self,False)]
        while stack:
            node,visit=stack.pop()
            if visit:order.append(node);continue
            if node in seen or not node.on:continue
            seen.add(node);stack.append((node,True));stack.extend((v,False) for v in node.parents)
        self.g=np.ones_like(self.v)
        for j,node in enumerate(reversed(order)):
            if j%500==0:tick()
            if node.back is not None:
                node.back(node.g);node.g=None;node.back=None;node.parents=()

def wrap(x,dtype=None):return x if isinstance(x,Tensor) else Tensor(np.asarray(x,dtype=dtype))
def stack(values):
    def back(g):
        for j,v in enumerate(values):v.addgrad(g[:,j])
    return Tensor(np.stack([v.v for v in values],1),tuple(values),back)

def cross(z,y):
    assert z.shape[:-1]==y.shape
    u=z.v.reshape(-1,z.shape[-1]);a=u-u.max(1,keepdims=True);e=np.exp(a);s=e.sum(1,keepdims=True);r=np.arange(len(a));ix=y.ravel();loss=(np.log(s[:,0])-a[r,ix]).mean();e/=s;e[r,ix]-=1;e/=len(r)
    return Tensor(loss,(z,),lambda g:z.addgrad(g.reshape(())*e.reshape(z.shape)))

