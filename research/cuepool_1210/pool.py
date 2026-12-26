"""Three-token SPORA T variant. One gate shared by the two fast sites, no new output head."""
import sys
from pathlib import Path
from types import FunctionType, SimpleNamespace
import numpy as np

HERE=Path(__file__).resolve().parent
EX=HERE.parent/'exclusion_1203'
sys.path.insert(0,str(EX))
import fit,objective
from fit import net,prior,fast190,fingerprint,OPTIONS
from schedule import SEEDS,schedule

TRAINED=('cue','constant')
ARMS=('constant','half','reverse','cue')


def stop():
    fit.stop()
    if any((d/'STOP').exists() for d in (HERE,HERE/'evidence',HERE/'results',EX/'results',HERE.parent/'valuelearn_1209')):
        raise SystemExit('STOP')


def mixture(p,tokens,w,arm):
    assert arm in ARMS and tokens.shape[-1]==3 and (tokens>0).all()
    x=tokens.reshape(-1,3)
    a=net.norm(p['tokens'][x[:,0]]+p['position'][0]);b=net.norm(p['tokens'][x[:,1]]+p['position'][1])
    cue=p['tokens'][x[:,2]]
    if arm=='constant':cue=p['position'][2]+np.zeros_like(cue.v)
    alpha=.5+.5*((net.norm(cue)@w)*.5).tanh()
    if arm=='half':alpha=alpha*0+.5
    if arm=='reverse':alpha=1-alpha
    return alpha*a+(1-alpha)*b,alpha


def run(params,w,arm,batch,*,state=None,mode='exact',grad=False):
    stop();tokens=batch[0];assert mode in ('off','exact') and w.shape==(net.D,1)
    gate=net.Tensor(w,track=grad);seen={}
    def memory(x,p,i,n,s,end,source,answers,writable,old,how,constant,tick):
        assert i in (2,4) and i not in seen and np.all(end==2) and constant is None
        # Keep the entire native computation at the initial fast matrices.
        base,_,values,_,gain=net.memory(x,p,i,n,s,end,source,answers,writable,None,'off',None,tick)
        prefix=f'm{i}.';mix,alpha=mixture(p,tokens,gate,arm)
        address=(net.direction(mix@p[prefix+'q'])*1.6).reshape(n,s,net.K)
        seen[i]=alpha.v.reshape(n,s).copy()
        initial=[p[prefix+'F'+k] for k in ('1','2')]
        zero=np.zeros((n,net.K,net.K),dtype=x.v.dtype)
        start=[m+zero for m in initial]
        f=start if old is None else [net.Tensor(old[prefix+'F'+k]) for k in ('1','2')]
        u=[net.Tensor(zero if old is None else old[prefix+'U'+k]) for k in ('1','2')]
        reads=[]
        for j in range(s):
            if j%4==0:tick()
            key=address[:,j:j+1]
            def read(matrices):return net.gelu(key@matrices[0])@matrices[1]
            reads.append(read(f)-read(start))
            allow=writable[:,j,None,None]
            if how=='exact' and allow.any():
                f,u=net.write(key,values.v[:,j:j+1],f,u,initial,allow,how)
        delta=net.stack(reads).reshape(n*s,1,net.K)@p[prefix+'out']
        terminal=np.array([0,0,1],dtype=x.v.dtype).reshape(1,3,1)
        after={prefix+tag+str(k+1):m.v.copy() for tag,group in [('F',f),('U',u)] for k,m in enumerate(group)}
        return base+gain*(delta*terminal),after,values,address,gain
    native=net.forward
    def frozen(v,track=False):return net.Tensor(v)
    f=FunctionType(native.__code__,dict(native.__globals__,memory=memory,Tensor=frozen),native.__name__,native.__defaults__,native.__closure__)
    f.__kwdefaults__=native.__kwdefaults__
    if batch[4] and batch[4]<tokens.shape[1]:
        f=objective.adapted(SimpleNamespace(forward=f,Tensor=net.Tensor,cross=net.cross))
    r=f(params,batch,state=state,mode=mode,grad=grad,tick=stop)
    assert set(seen)=={2,4} and np.array_equal(seen[2],seen[4]) and np.isfinite(r['scores']).all()
    r['alpha']=seen[2]
    if grad:
        assert gate.g is not None and np.isfinite(gate.g).all() and all(not v.any() for v in r.pop('grad').values())
        r['gateGrad']=gate.g.copy()
    return r


def lesson(rows):
    x=np.array([[s,q] for s,q,y,z in rows]);source=np.array([[1,0]]*3)
    labels=np.array([[y+1,(y if i==1 else z)+1] for i,(s,q,y,z) in enumerate(rows)])
    writable=source.copy();writable[2]=0
    return x,source,labels,writable,1,OPTIONS


def blind(x):
    z=np.zeros(x.shape[:2],int)
    return x,z,z+1,z,0,OPTIONS
