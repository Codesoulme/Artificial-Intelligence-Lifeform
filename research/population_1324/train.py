"""Online latent memories with a population prior, one write at a time."""
from pathlib import Path
import time
import sys
from itertools import product
import json
import hashlib
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from latent_1320.train import read,save,digest,SEEDS,stream,estimate,samples

from speed_1322.train import filter_all,decide

MAIN='population'
NAMES=(MAIN,'binary','separate','shared')
CASES=dict(own=[0]*8,echo=[1]*8,alternating=[0,1]*4,half=[0,.5]*4,
           exception=[1]*7+[0],continuous=[.1,.9,.3,.7,.2,.8,.6,.4])
POLICIES=np.array([[1,0,0],[0,1,0],[0,0,1],[.5,.5,0],[.5,0,.5],[0,.5,.5],[1/3]*3])
INITIAL=np.array([[1/12]*3+[1/6]*3+[1/4],[1/6]*3+[0]*3+[.5],[0]*6+[1],[1/3]*3+[0]*4])


def train():
    return dict(seed=761324,batch=64,conditions=CASES)


def agenda(rng):
    for i in range(16):
        for k in rng.permutation(7):
            yield int(k),i
        if i in (0,1,14,15):
            yield 7,i if i<2 else i-12


def material(fit):
    rng=np.random.default_rng(fit['seed'])
    order=list(agenda(rng))
    raw=rng.random((5,16,8,fit['batch']))
    a,b,_,y=stream(raw[:4],.08)
    for case,r in fit['conditions'].items():
        yield case,order,a,np.where(raw[4]<np.asarray(r)[None,:,None],a,b),y


def fingerprint(data):
    buf=json.dumps(data,sort_keys=True,allow_nan=False,separators=(',',':')).encode()
    return hashlib.sha256(buf).hexdigest()


class Memory:
    def __init__(self,params,batch=1):
        self.params=json.loads(json.dumps(params))
        self.batch=batch
        self.bank={}
        entry,stay=params['enter'],params['stay']
        e=entry/(1-stay+entry)
        noise=np.array([[1-entry,entry],[1-stay,stay]])
        grid=list(product(params['rates'],[0.,.5,1.]))
        self.jump=np.array([np.kron([[1-p,p],[p,1-p]],np.kron(noise,noise)) for p,c in grid])
        y,u,v=np.asarray(list(product(range(2),repeat=3))).T
        self.left=y^u
        self.right=y^v
        self.copy=np.array([c for p,c in grid])[:,None,None]
        base=.5*np.where(u,e,1-e)*np.where(v,e,1-e)
        self.prior=np.broadcast_to(base,(len(grid),batch,8))/len(grid)

    def write(self,key,a,b):
        a,b=np.asarray(a).reshape(-1),np.asarray(b).reshape(-1)
        if not isinstance(key,str) or not key or a.size!=self.batch or b.size!=self.batch:
            raise ValueError('invalid address or batch')
        if not (np.isin(a,[0,1]).all() and np.isin(b,[0,1]).all()):
            raise ValueError('binary evidence required')
        d=self.bank[key]@self.jump if key in self.bank else self.prior
        law=(a[:,None]==self.left)*(self.copy*(a==b)[:,None]+(1-self.copy)*(b[:,None]==self.right))
        d=d*law
        d/=d.sum(axis=(0,2),keepdims=True)
        if not np.isfinite(d).all():
            raise ValueError('invalid likelihood')
        self.bank[key]=d
        return self.read(key)

    def read(self,key):
        if key not in self.bank:
            return np.full((len(NAMES),self.batch),.5)
        likelihood=np.zeros((self.batch,len(POLICIES)))
        with np.errstate(divide='ignore'):
            for label,d in self.bank.items():
                if label!=key:
                    m=d.reshape(-1,3,self.batch,8).sum(axis=(0,3)).T
                    likelihood+=np.log(m@POLICIES.T)
            scores=likelihood[None]+np.log(INITIAL)[:,None,:]
        w=np.exp(scores-scores.max(axis=2,keepdims=True))@POLICIES
        target=self.bank[key].reshape(-1,3,self.batch,8).sum(axis=0)
        return (w*target[:,:,4:].sum(2).T).sum(2)/(w*target.sum(2).T).sum(2)

    def snapshot(self,lane=0):
        body=dict(format=1,params=json.loads(json.dumps(self.params)),items=[[k,v[:,lane,:].tolist()] for k,v in self.bank.items()])
        return dict(body=body,checksum=fingerprint(body))

    @classmethod
    def restore(cls,record):
        body=record['body']
        if body['format']!=1 or record['checksum']!=fingerprint(body):
            raise ValueError('damaged snapshot')
        memory=cls(body['params'])
        for key,values in body['items']:
            v=np.array(values,float)
            if (not isinstance(key,str) or not key or key in memory.bank or v.shape!=(len(memory.jump),8)
                    or not np.isfinite(v).all() or v.min()<0 or abs(v.sum()-1)>1e-10):
                raise ValueError('invalid state')
            memory.bank[key]=v[:,None,:]
        return memory


def targets(a,b,y,order,copies):
    ref=[]
    for k,c in enumerate(copies):
        p,_=filter_all(a[:,k],b[:,k],dict(rates=[.08],enter=.08,stay=.5),0.,[c]*len(a))
        ref.append(p)
    return np.stack([y[i,k] for k,i in order]),np.stack([ref[k][i] for k,i in order])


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
