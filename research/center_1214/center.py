"""T1214. Subtract the mean individual change at eight frozen training queries."""
from collections import Counter
from pathlib import Path
from types import FunctionType,SimpleNamespace
import sys,json,hashlib,gzip
import numpy as np
HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'projection_1212'
sys.path.insert(0,str(PREV))
import project,train
from project import net,prior,SEEDS,TRAINED,lesson,blind,learn,mixture,objective,fingerprint,schedule
from pool import OPTIONS


def stop():
    project.stop()
    if any((d/'STOP').exists() for d in (HERE,HERE/'evidence',HERE/'results',PREV/'results',HERE.parent/'sign_1213')):
        raise SystemExit('STOP')


def archive(key):
    root=PREV/'results';buf=(root/key).read_bytes()
    if not key.endswith('.gz'):buf=buf.replace(b'\r\n',b'\n')
    assert hashlib.sha256(buf).hexdigest()==json.loads((root/'records.json').read_bytes())[key]
    return json.loads(gzip.decompress(buf) if key.endswith('.gz') else buf)


def references(p,w,arm,questions):
    params={k:net.Tensor(v) for k,v in p.items()}
    mixed,_=mixture(params,np.asarray(questions),net.Tensor(w),arm)
    return {k:(net.direction(mixed@params[k+'.q'])*1.6).v for k in ('m2','m4')}


def restore(base,gate,seed,arm,trained):
    stop();p,w,meta=project.load(base,gate,seed,arm)
    assert json.loads((trained/'train.json').read_bytes())==archive(f'{seed}-{arm}-s96/train.json')
    update,_,_=train.resume(trained,meta,96)
    raw=[tuple(r[1]) for step in schedule(seed) for r in step[:2]]
    stored=[tuple(x[1]) for i in (24,48,72,96) for r in archive(f'{seed}-{arm}-s{i}/train.json')['records'] for x in r['rows'][:2]]
    assert stored==raw and len(raw)==192
    counts=Counter(raw);assert len(counts)==8 and set(counts.values())=={24}
    questions=sorted(counts);ref=references(p,w,arm,questions)
    for a in [*update.values(),*ref.values()]:a.flags.writeable=False
    meta.update(projection=fingerprint(update),centers=fingerprint(ref),questions=questions)
    return p,w,update,ref,meta


def unchanged(meta,p,w,update,ref):
    assert meta['shared']==fingerprint(p) and meta['gate']==fingerprint({'w':w})
    assert meta['projection']==fingerprint(update) and meta['centers']==fingerprint(ref)


def run(params,w,arm,update,batch,ref,*,state=None,mode='exact',grad=False):
    stop();tokens=batch[0];assert mode in ('off','exact') and w.shape==(net.D,1)
    gate=net.Tensor(w);seen={};centers={}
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
        reads=[];mean=None
        if ref is not None:
            anchors=net.Tensor(ref[f'm{i}'][None,:,:])
            def response(mats):return net.gelu(anchors@mats[0])@mats[1]
            original=response(start)
            centers[prefix]=[]
        for j in range(s):
            if j%4==0:tick()
            key=address[:,j:j+1]
            def read(matrices):return net.gelu(key@matrices[0])@matrices[1]
            difference=read(f)-read(start)
            if ref is not None:
                if mean is None:mean=(response(f)-original).mean(1)
                centers[prefix].append(mean.v.copy())
                difference=difference-mean
            reads.append(difference)
            allow=writable[:,j,None,None]
            if how=='exact' and allow.any():
                mean=None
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
    r['alpha']=seen[2];r['centers']={k:np.concatenate(v,axis=1) for k,v in centers.items()}
    if grad:
        assert gate.g is None and all(not v.any() for v in r.pop('grad').values())
        r['projection']={k:v.g.copy() for k,v in proj.items()}
        assert all(np.isfinite(v).all() for v in r['projection'].values())
    return r
