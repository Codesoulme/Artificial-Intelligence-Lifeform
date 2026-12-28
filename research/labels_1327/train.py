"""Shared feature induction and reversible evidence for task-local labels."""
from collections import Counter
from itertools import product
from pathlib import Path
import json
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from blocks_1326.train import read,save,digest,SEEDS,fingerprint

MAIN='learned'
CASES={'base':(3,8,12),'wide':(5,12,24),'higher':(5,12,24)}
STAGES=('bad','clean','remove')


def train():
    return dict(seed=761327,count=96,conditions={k:list(v) for k,v in CASES.items()})


def tasks(fit):
    rng=np.random.default_rng(fit['seed'])
    for name in ('base','wide','higher'):
        d,n,q=fit['conditions'][name]
        grid=list(product(range(3),repeat=d))
        for i in range(fit['count']):
            m=3 if name=='higher' else int(rng.integers(1,3))
            cols=rng.permutation(d)[:m]
            vocab=rng.permutation(1000)
            rows=[grid[k] for k in rng.permutation(len(grid))[:n+q]]
            labels=[int(vocab[sum(row[j]*3**t for t,j in enumerate(cols))]) for row in rows]
            yield f'{name}/{i}',list(zip(rows[:n],labels[:n])),rows[n:],labels[n:]


def batch(rng):
    grid=np.array(list(product(range(3),repeat=3)))
    x=grid[rng.random((96,27)).argsort(axis=1)[:,:9]]
    order=rng.random((96,3)).argsort(axis=1)
    two=rng.integers(2,size=(96,1))
    z=np.take_along_axis(x,order[:,None,:],axis=2)
    codes=z[:,:,0]+3*two*z[:,:,1]
    y=np.take_along_axis(rng.random((96,27)).argsort(axis=1),codes,axis=1)
    i,j=np.triu_indices(8,1)
    a=x[:,i]==x[:,j]
    b=(y[:,i]==y[:,j])[:,:,None]
    counts=np.stack([(a&b).sum(1),(a&~b).sum(1),(~a&b).sum(1),(~a&~b).sum(1)],axis=-1)
    match=y[:,:8]==y[:,8:]
    return np.log1p(counts.astype(float)),(x[:,:8]!=x[:,8:]).astype(float),np.column_stack([match,~match.any(1)])


def gradient(params,features,mismatch,target):
    w,v,bias=params
    a=np.concatenate([features,np.ones((*features.shape[:2],1))],axis=2)
    h=np.tanh(a@w)
    raw=h@v
    strength=np.logaddexp(0,raw)
    logits=bias[0]-(strength[:,None,:]*mismatch).sum(2)
    logits=np.column_stack([logits,np.zeros(len(a))])
    exp=np.exp(logits-logits.max(axis=1,keepdims=True))
    prob=exp/exp.sum(axis=1,keepdims=True)
    mass=(prob*target).sum(axis=1,keepdims=True)
    loss=-float(np.log(mass).mean())
    delta=((prob-prob*target/mass)/len(a))[:,:-1]
    dr=-(delta[:,:,None]*mismatch).sum(1)/(1+np.exp(-raw))
    dh=dr[:,:,None]*v*(1-h*h)
    return loss,[a.reshape(-1,5).T@dh.reshape(-1,12),h.reshape(-1,12).T@dr.ravel(),np.array([delta.sum()])]


def fit_model(seed):
    rng=np.random.default_rng(seed)
    params=[rng.normal(0,.2,(5,12)),rng.normal(0,.2,12),np.zeros(1)]
    avg=[np.zeros_like(x) for x in params]
    sq=[np.zeros_like(x) for x in params]
    trace=dict(loss=[],gradient=[])
    for i in range(1,801):
        sample=batch(rng)
        loss,grads=gradient(params,*sample)
        if i in (1,200,400,800):
            trace['loss'].append(loss)
        for j,(x,g) in enumerate(zip(params,grads)):
            if i==1:
                idx=np.unravel_index(abs(g).argmax(),g.shape)
                old=x[idx]
                x[idx]=old+1e-5
                hi=gradient(params,*sample)[0]
                x[idx]=old-1e-5
                lo=gradient(params,*sample)[0]
                x[idx]=old
                trace['gradient'].append(abs(float(g[idx])-(hi-lo)/2e-5))
        for j,(x,g) in enumerate(zip(params,grads)):
            avg[j]=.9*avg[j]+.1*g
            sq[j]=.999*sq[j]+.001*g*g
            x-=.02*(avg[j]/(1-.9**i))/(np.sqrt(sq[j]/(1-.999**i))+1e-8)
    assert max(trace['gradient'])<1e-6
    return params,trace


class Evidence:
    def __init__(self,d):
        self.d=d
        self.slots=[]
        self.version=0
        self.labels=Counter()
        self.fields=[Counter() for _ in range(d)]
        self.pairs=[Counter() for _ in range(d)]
        self.counts=np.zeros((d,4),dtype=int)

    def _adjust(self,row,sign):
        x,y=row
        items=[(self.labels,y)]
        for j,u in enumerate(x):
            items.extend([(self.fields[j],u),(self.pairs[j],(u,y))])
        def update():
            for counter,key in items:
                counter[key]+=sign
                if not counter[key]:
                    del counter[key]
        if sign<0:
            update()
        n=sum(self.labels.values())
        for j,u in enumerate(x):
            s=self.fields[j][u]
            t=self.labels[y]
            both=self.pairs[j][u,y]
            self.counts[j]+=sign*np.array([both,s-both,t-both,n-s-t+both])
        if sign>0:
            update()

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

    def infer(self,params,queries):
        w,v,bias=params
        a=np.column_stack([np.log1p(self.counts.astype(float)),np.ones(self.d)])
        cost=np.logaddexp(0,np.tanh(a@w)@v)
        rows=self.active()
        labels=sorted(self.labels)
        if not rows:
            return [-1]*len(queries),np.ones((len(queries),1))
        x,y=map(np.array,zip(*rows))
        mismatch=np.array(queries)[:,None,:]!=x
        scores=np.exp(bias[0]-(mismatch*cost).sum(2))
        weights=scores@(y[:,None]==labels)
        prob=np.column_stack([weights,np.ones(len(scores))])/(1+scores.sum(1,keepdims=True))
        ans=[labels[j] if p[j]>=.75 and j<len(labels) else -1 for p,j in zip(prob,prob.argmax(1))]
        return ans,prob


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
