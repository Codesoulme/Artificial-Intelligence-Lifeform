"""Same shared-matrix VJP, accumulated in one product instead of a stack of outer products."""
from tape189 import Tensor,wrap
original=Tensor.__matmul__

def shared(self,x):
    b=wrap(x,self.v.dtype)
    if len(b.shape)!=2 or len(self.shape)<=2:return original(self,b)
    n=self.shape[-1];m=b.shape[1]
    def back(g):
        y=g.reshape(-1,m)
        if self.on:self.addgrad((y@b.v.T).reshape(self.shape))
        if b.on:b.addgrad(self.v.reshape(-1,n).T@y)
    return Tensor(self.v@b.v,(self,b),back)

def enable():Tensor.__matmul__=shared
