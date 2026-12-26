"""T1212. Only the projection of read differences is trainable."""
import sys,json,gzip
from types import FunctionType,SimpleNamespace
from pathlib import Path
from hashlib import sha256
import numpy as np
HERE=Path(__file__).resolve().parent
CUE=HERE.parent/'cuepool_1210'
sys.path.insert(0,str(CUE))
import pool,learn
from pool import net,objective,mixture,lesson,blind,schedule,fingerprint,prior,SEEDS,TRAINED


def stop():
    pool.stop()
    if any((d/'STOP').exists() for d in (HERE,HERE/'results',HERE/'evidence',HERE.parent/'gain_1211')):
        raise SystemExit('STOP')


def read(key):
    folder=CUE/'results';raw=(folder/key).read_bytes()
    if not key.endswith('.gz'):raw=raw.replace(b'\r\n',b'\n')
    assert sha256(raw).hexdigest()==json.loads((folder/'records.json').read_bytes())[key]
    return json.loads(gzip.decompress(raw) if key.endswith('.gz') else raw)


def load(base,gate,seed,arm):
    stop();p,shared=learn.backbone(base,seed)
    assert read(f'{seed}-{arm}-s96/train.json')==json.loads((gate/'train.json').read_bytes())
    w,_,_=learn.resume(gate,seed,arm,96,shared);w.flags.writeable=False
    return p,w,dict(shared=shared,gate=fingerprint({'w':w}),seed=seed,arm=arm)


def zeros(dtype=np.float32):return {k:np.zeros((64,128),dtype=dtype) for k in ('m2','m4')}


def run(params,w,arm,update,batch,*,state=None,mode='exact',grad=False):
    stop();tokens=batch[0];assert mode in ('off','exact') and w.shape==(net.D,1)
    gate=net.Tensor(w);seen={}
    assert set(update)=={'m2','m4'} and all(a.shape==(net.K,net.D) for a in update.values())
    proj={k:net.Tensor(v,track=grad) for k,v in update.items()}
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
        delta=net.stack(reads).reshape(n*s,1,net.K)@(p[prefix+'out']+proj[f'm{i}'])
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
        assert gate.g is None and all(not v.any() for v in r.pop('grad').values())
        r['projection']={k:v.g.copy() for k,v in proj.items()}
        assert all(np.isfinite(v).all() for v in r['projection'].values())
    return r
