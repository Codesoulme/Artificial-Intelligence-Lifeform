"""Single-write SPORA T: energy of the query in the changed fast weights."""
from pathlib import Path
import sys,argparse,hashlib,gzip,json
import numpy as np
HERE=Path(__file__).resolve().parent
CTX=HERE.parent/'context_1217'
sys.path.insert(0,str(CTX))
from context_key import (net,prior,restore,archive,run,fingerprint,blind,stop as previous,
                         SEEDS,TRAINED,learn,OPTIONS,unchanged)
SITES=('m2.','m4.')


def stop():
    previous()
    for d in (HERE,HERE/'evidence',HERE/'results',HERE.parent/'prior_1221'):
        if (d/'STOP').exists():raise SystemExit('STOP')


def cli():
    p=argparse.ArgumentParser()
    for k in ('dest','base','gate'):p.add_argument(k,type=Path)
    p.add_argument('seed',type=int,choices=SEEDS)
    p.add_argument('arm',choices=TRAINED)
    p.add_argument('trained',type=Path)
    return p


def inputs(seed,arm):
    keys=set()
    for n in (24,48,72,96):
        for record in archive(f'{seed}-{arm}-s{n}/train.json')['records']:
            keys.update(tuple(r[1]) for r in record['rows'])
    assert len(keys)==24
    return np.array(sorted(keys))[:,None,:]


def split(z):
    x=np.sort(np.std(z.astype(float),axis=-1).ravel())
    assert len(x)==24 and np.isfinite(x).all()
    def cost(i):return float(i*x[:i].var()+(len(x)-i)*x[i:].var())
    i=min(range(1,len(x)),key=cost)
    a,b=float(x[:i].mean()),float(x[i:].mean())
    assert a<b
    return dict(count=i,low=a,high=b,threshold=(a+b)/2,cost=cost(i))


def energy(k,d):
    # k: [individual, question, width]. d is shared only within an individual.
    a=k.astype(float);u=d.astype(float)
    denom=(a*a).sum(-1)*(u*u).sum((1,2))[:,None]
    num=np.square(a@u).sum(-1)
    v=np.divide(num,denom,out=np.zeros_like(denom),where=denom>0)
    assert np.isfinite(v).all() and v.min()>=0 and v.max()<=1+1e-12
    return v


def output(z0,z1,e,threshold):
    enabled=e.mean(-1)>.5
    old=z0.argmax(-1);delta=(z1.astype(float)-z0).argmax(-1)
    known=z0.astype(float).std(-1)>threshold
    return dict(forced=np.where(enabled,delta,old),
                selective=np.where(enabled,delta,np.where(known,old,-1)),
                native=z1.argmax(-1),ungated=delta,
                gatedNative=np.where(enabled,z1.argmax(-1),old),
                frozen=old,empty=np.where(known,old,-1))


class Reader:
    def __init__(self,base,gate,seed,arm,trained):
        stop()
        self.p,self.w,self.u,self.meta=restore(base,gate,seed,arm,trained)
        self.arm=arm
        for a in self.p.values():a.flags.writeable=False
        x=inputs(seed,arm)
        z=self.forward(blind(x),None)['scores'][:,0]
        self.fit=dict(inputs=x[:,0].tolist(),scores=z.tolist(),**split(z))

    def forward(self,batch,state,mode='off'):
        stop()
        return run(self.p,self.w,self.arm,self.u,batch,True,state=state,mode=mode)

    def teach(self,x,y,state,enabled=True):
        one=np.ones(x.shape[:2],int)
        return self.forward((x,one,y,one,1,OPTIONS),state,'exact' if enabled else 'off')

    def read(self,x,state,fake=1):
        a,b,c,d,e,f=blind(x);batch=(a,b,c*fake,d,e,f)
        base=self.forward(batch,None)
        changed=self.forward(batch,state)
        assert all(np.array_equal(v,changed['state'][k]) for k,v in state.items())
        signals=[]
        for k in SITES:
            assert np.array_equal(base['keys'][k],changed['keys'][k])
            signals.append(energy(changed['keys'][k],state[k+'F1'].astype(float)-self.p[k+'F1']))
        z0,z1=base['scores'],changed['scores']
        e=np.stack(signals,axis=-1)
        return dict(before=z0,after=z1,energy=e,**output(z0,z1,e,self.fit['threshold'])),changed['keys']

    def check(self):
        unchanged(self.meta,self.p,self.w,self.u)
        stop()


def trace(seed,arm,cue):
    k=f'{seed}-{arm}-c{cue}/trace.json.gz';folder=CTX/'results'
    buf=(folder/k).read_bytes()
    assert hashlib.sha256(buf).hexdigest()==json.loads((folder/'records.json').read_bytes())[k]
    return json.loads(gzip.decompress(buf))


def reset(*states):
    for state in states:
        for v in state.values():v.fill(0)
