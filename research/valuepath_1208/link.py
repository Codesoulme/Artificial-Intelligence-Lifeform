"""Isolated training-only alternative to detaching the first receipt's value vector."""
from types import FunctionType,SimpleNamespace
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
EX=HERE.parent/'exclusion_1203'
sys.path.insert(0,str(EX))
import fit,objective
from fit import net,OPTIONS


def stop():
    fit.stop()
    if any((p/'STOP').exists() for p in (HERE,HERE/'evidence',EX/'results',HERE.parent/'cuepairs_1207')):
        raise SystemExit('STOP')


def connected():
    def memory(x,p,i,n,s,end,source,answers,writable,state,mode,constant,tick):
        assert constant is None and i in (2,4) and s==2 and mode in ('exact','off')
        assert not writable[:,1:].any()
        prefix=f'm{i}.'
        # Native memory indexes constant[prefix][:,j:j+1] only when the
        # current segment has an enabled write. No query labels enter this tensor.
        value=net.direction(p[prefix+'values'][answers[:,:1]])
        return net.memory(x,p,i,n,s,end,source,answers,writable,state,mode,{prefix:value},tick)
    f=net.forward
    train=FunctionType(f.__code__,dict(f.__globals__,memory=memory),f.__name__,f.__defaults__,f.__closure__)
    train.__kwdefaults__=f.__kwdefaults__
    return objective.adapted(SimpleNamespace(forward=train,Tensor=net.Tensor,cross=net.cross))


def batch(rows):
    x=np.array([[s,q] for s,q,y,z in rows]);source=np.array([[1,0]]*3)
    labels=np.array([[y+1,(y if i==1 else z)+1] for i,(s,q,y,z) in enumerate(rows)])
    writable=source.copy();writable[2]=0
    return x,source,labels,writable,1,OPTIONS


def forward(p,rows,link):
    run=connected() if link else objective.adapted(net)
    return run(p,batch(rows),mode='exact',grad=True,tick=stop)
