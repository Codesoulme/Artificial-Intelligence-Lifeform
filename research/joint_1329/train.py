"""Shared log-linear mixture over reversible joint projections."""
from collections import Counter
from itertools import product,combinations
from pathlib import Path
import json
import hashlib
import gzip
import math
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
MAIN='learned'
SEEDS=(282000,283000)
CASES=('unique','merged','override','duplicate','broken')
STAGES=('bad','clean','remove')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fingerprint(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()


def save(dest,name,data):
    dest.mkdir(exist_ok=True,parents=True)
    blob=(json.dumps(data,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
    (dest/name).write_bytes(gzip.compress(blob,compresslevel=5,mtime=0) if name.endswith('.gz') else blob)


def read(path):
    blob=path.read_bytes()
    return json.loads(gzip.decompress(blob) if path.suffix=='.gz' else blob)


def train():
    return dict(seed=761329,count=48,n=16,q=24)


def tasks(fit):
    rng=np.random.default_rng(fit['seed'])
    grid=list(product(range(3),repeat=5))
    n=fit['n']
    for i in range(fit['count']):
        a,b,c,e,_=rng.permutation(5)
        vocab=rng.permutation(1000)
        table=rng.integers(6,size=27)
        base=[grid[k] for k in rng.permutation(len(grid))[:n+fit['q']]]
        decoy=rng.integers(3,size=fit['q'])
        for case in CASES:
            xs,ys,keys,flags=[],[],[],[]
            for j,x in enumerate(base):
                p=x[a]+3*x[b]+9*x[c]
                flip=case=='override' and x[a]==x[e]==0
                offset=p if case=='unique' else (table[p]+flip)%6
                u=int(decoy[j-n]) if case=='broken' and j>=n else x[a]
                xs.append(x+(u,) if case in ('duplicate','broken') else x)
                ys.append(int(vocab[offset]))
                keys.append((p,flip))
                flags.append(flip or u!=x[a])
            yield f'{case}/{i}',list(zip(xs[:n],ys[:n])),xs[n:],ys[n:],keys,flags[n:]


def subsets(d):
    return [cols for m in range(1,5) for cols in combinations(range(d),m)]


def batch(rng):
    grid=np.array(list(product(range(3),repeat=5)))
    x=grid[rng.random((32,243)).argsort(axis=1)[:,:20]]
    order=rng.random((32,5)).argsort(axis=1)
    width=rng.integers(1,4,size=(32,1))
    z=np.take_along_axis(x,order[:,None,:],axis=2)
    codes=z[:,:,0]+3*(width>=2)*z[:,:,1]+9*(width>=3)*z[:,:,2]
    table=rng.integers(6,size=(32,27))
    use=rng.integers(2,size=(32,1)).astype(bool)
    y=np.where(use,np.take_along_axis(table,codes,axis=1),codes)
    cols=subsets(5)
    mask=np.array([[3**j if j in c else 0 for c in cols] for j in range(5)])
    keys=(x@mask).transpose(0,2,1)
    def distinct(a):
        return 1+(np.diff(np.sort(a,axis=-1),axis=-1)!=0).sum(-1)
    r=distinct(keys[:,:,:16])
    valid=r==distinct(keys[:,:,:16]*27+y[:,None,:16])
    labels=distinct(y[:,:16])[:,None]
    sizes=np.array([len(c) for c in cols])
    f=np.zeros((*r.shape,6))
    f[:,:,:4]=np.eye(4)[sizes-1]
    f[:,:,4]=16-r
    f[:,:,5]=r==labels
    base=np.where(valid,-np.log([math.comb(5,int(s)) for s in sizes]),-np.inf)
    match=keys[:,:,:16,None]==keys[:,:,None,16:]
    hit=match & (y[:,None,:16,None]==y[:,None,None,16:])
    truth=np.where(match.any(2),hit.any(2),1/(1+labels[:,:,None]))
    return f,base,truth


def gradient(w,f,base,truth):
    u=f@w+base
    a=np.exp(u-u.max(axis=1,keepdims=True))
    a/=a.sum(axis=1,keepdims=True)
    p=(a[:,:,None]*truth).sum(1)
    loss=-np.log(p+1e-9).mean()+.0005*(w@w)
    delta=(a[:,:,None]*(p[:,None,:]-truth)/(p[:,None,:]+1e-9)).sum(2)/p.size
    return float(loss),(f*delta[:,:,None]).sum((0,1))+.001*w


def fit_model(seed):
    rng=np.random.default_rng(seed)
    w=rng.normal(0,.05,6)
    avg=sq=0
    trace=dict(loss=[],gradient=[])
    for i in range(1,321):
        data=batch(rng)
        loss,g=gradient(w,*data)
        if i in (1,80,160,320):
            trace['loss'].append(loss)
        if i==1:
            for j,d in enumerate(np.eye(6)*1e-5):
                slope=(gradient(w+d,*data)[0]-gradient(w-d,*data)[0])/2e-5
                trace['gradient'].append(float(abs(slope-g[j])))
            assert max(trace['gradient'])<1e-6
        avg=.9*avg+.1*g
        sq=.999*sq+.001*g*g
        w-=.04*(avg/(1-.9**i))/(np.sqrt(sq/(1-.999**i))+1e-8)
    fixed=np.zeros(6)
    fixed[4]=math.log(6)
    return dict(learned=w,uniform=np.zeros(6),six=fixed),trace


class Evidence:
    def __init__(self,d):
        self.d=d
        self.slots=[]
        self.version=0
        self.labels=Counter()
        self.tables={c:{} for c in subsets(d)}

    def _adjust(self,row,sign):
        x,y=row
        def adjust(counter):
            counter[y]+=sign
            if not counter[y]:
                del counter[y]
        adjust(self.labels)
        for c,table in self.tables.items():
            key=tuple(x[j] for j in c)
            counts=table.setdefault(key,Counter())
            adjust(counts)
            if not counts:
                del table[key]

    def write(self,row,version,position=None):
        if version!=self.version or (position is not None and
                (not 0<=position<len(self.slots) or self.slots[position] is None)):
            raise ValueError('stale or absent')
        if row is not None:
            x,y=row
            if len(x)!=self.d or type(y)!=int or y<0 or any(type(u)!=int for u in x):
                raise ValueError('invalid example')
            row=tuple(x),y
        if position is not None:
            self._adjust(self.slots[position],-1)
            self.slots[position]=row
        elif row is not None:
            self.slots.append(row)
        else:
            raise ValueError('empty append')
        if row is not None:
            self._adjust(row,1)
        self.version+=1

    def active(self):
        return [r for r in self.slots if r is not None]

    def snapshot(self):
        data=json.loads(json.dumps(dict(d=self.d,version=self.version,slots=self.slots)))
        return dict(body=data,checksum=fingerprint(data))

    @classmethod
    def restore(cls,state):
        d=state['body']
        if fingerprint(d)!=state['checksum']:
            raise ValueError('damaged state')
        obj=cls(d['d'])
        for row in d['slots']:
            if row is not None:
                obj.write(row,obj.version)
            else:
                obj.slots.append(None)
        if d['version']<len(obj.slots):
            raise ValueError('invalid version')
        obj.version=d['version']
        return obj

    def infer(self,models,queries):
        labels=sorted(self.labels)
        n=sum(self.labels.values())
        prior=[]
        features=[]
        votes=[]
        for cols,table in self.tables.items():
            if any(len(freq)!=1 for freq in table.values()):
                continue
            size=len(cols)
            prior.append(-math.log(math.comb(self.d,size)))
            features.append([int(size==j) for j in range(1,5)]+[n-len(table),int(len(table)==len(labels))])
            pos=[labels.index(next(iter(freq))) if (freq:=table.get(tuple(q[j] for j in cols))) else -1
                 for q in queries]
            votes.append(pos)
        if not votes:
            return {name:([-1]*len(queries),np.eye(len(labels)+1)[[-1]*len(queries)]) for name in models}
        lookup=np.eye(len(labels)+1)
        lookup[-1]=1/(len(labels)+1)
        policies=lookup[votes]
        result={}
        for name,w in models.items():
            u=np.array(features)@w+prior
            a=np.exp(u-u.max())
            p=np.tensordot(a/a.sum(),policies,axes=1)
            actions=[labels[j] if j<len(labels) and r[j]>=.75-1e-12 else -1 for r,j in zip(p,p.argmax(1))]
            result[name]=actions,p
        return result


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
    print('Locked evaluation archives',len(result))
