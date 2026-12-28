"""Online review with a pending-feedback queue and a serializable paired memory."""
from pathlib import Path
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from pairmemory_1346.train import read,save,digest,SEEDS,fingerprint,rounded,decide,GRID
from recheck_1343.train import features
MAIN='active'
ARMS=(MAIN,'complete','rotate','empty','all_locked','none_locked','shift_locked')


def train():
    return dict(seeds=[2761473,2761474],widths=[6,8],count=128,length=64)


def pretrained(seed):
    return read(ROOT.parent/'pairmemory_1346'/'results'/f'{seed}.json.gz')['model']


def world(u,k):
    rng=np.random.default_rng(u)
    rate=.16*rng.integers(2,size=128)
    high=rng.integers(2,size=128).astype(bool)
    stream=[]
    for _ in range(64):
        p=rng.uniform([.75,.5,.5],[.875,.9,.9],size=(128,3))
        y=rng.integers(k,size=128)
        ok=rng.random((128,3))<p
        x=(y[:,None]+(~ok)*rng.integers(1,k,size=(128,3)))%k
        echo=rng.random(128)<np.where(high,.9,.02)
        x[echo,2]=x[echo,1]
        stream.append((p,x,y,echo))
        high^=rng.random(128)<rate
    return stream


def drift(state):
    return state*(1-GRID[:,None])+state[:,:,::-1]*GRID[:,None]


class Reviewer:
    def __init__(self,params,k,mode,snapshot=None):
        self.k=k
        self.mode=mode
        self.params=params
        z=params['z']
        self.base=np.array(params['weights'])[:,None]*[1-z['frac'],z['frac']]
        self.done=0
        self.clock=0
        self.pending=[]
        self.received=0
        self.chain='start'
        self.state=np.tile(self.base,(128,1,1))
        if snapshot is not None:
            assert snapshot['mode']==mode and snapshot['k']==k
            self.done=snapshot['done']
            self.clock=snapshot['clock']
            self.received=snapshot['received']
            self.chain=snapshot['chain']
            self.pending=list(snapshot['pending'])
            self.state=np.asarray(snapshot['state'])
            assert [v['time'] for v in self.pending]==list(range(self.done,self.clock))

    def snapshot(self):
        return dict(mode=self.mode,k=self.k,state=self.state.tolist(),done=self.done,
                    clock=self.clock,received=self.received,pending=list(self.pending),chain=self.chain)

    def receive(self,now,correct):
        item=self.pending.pop(0)
        assert item['time']==self.done==now-2
        ids=item['ids']
        assert len(ids)==len(correct)==len(set(ids))
        if ids:
            c=np.array(item['confidence'])
            mismatch=np.where(correct,1-c,1-(1-c)/(self.k-1))
            error=mismatch[:,None]*(1-np.array([self.params['z']['l'],self.params['z']['h']]))
            lik=np.where(np.array(item['match'])[:,None],1-error,error)
            a=self.state[ids]*lik[:,None,:]
            self.state[ids]=a/a.sum((1,2),keepdims=True)
        self.state=drift(self.state)
        self.done+=1
        self.received+=len(ids)

    def forecast(self):
        assert self.done==max(0,self.clock-1)
        current=self.state if self.clock==0 else drift(self.state)
        z=self.params['z']
        r=current.sum(1)@np.array([z['l'],z['h']])
        if self.mode in ('empty','none_locked'):
            r=np.full(128,self.base.sum(0)@np.array([z['l'],z['h']]))
        if self.mode=='shift_locked':
            r=np.roll(r,1)
        return r

    def select(self,p,r,locked):
        if self.mode.endswith('_locked'):
            return locked.copy()
        if self.mode=='rotate':
            return np.arange(32)+(self.clock%4)*32
        value=features(p)@self.params['policy']['coef']
        return np.argsort(-rounded(value*(1-r)),kind='stable')[:32]

    def record(self,p,idx,matches,r,values):
        assert len(idx)==len(set(idx))==32
        if self.mode in ('complete','all_locked'):
            ids=np.arange(128)
        elif self.mode in ('none_locked','empty'):
            ids=np.array([],dtype=int)
        else:
            ids=idx
        assert len(ids)==len(matches)
        self.pending.append(dict(time=self.clock,ids=ids.tolist(),match=matches.tolist(),
                                 confidence=p[ids,2].tolist()))
        rec=dict(idx=idx.tolist(),forecasts=rounded(r).tolist(),values=values.tolist())
        self.chain=fingerprint(dict(before=self.chain,record=rec))
        self.clock+=1
        return rec


def due(agent,stream,now):
    if now>=2:
        i=now-2
        _,x,y,_=stream[i]
        ids=agent.pending[0]['ids']
        agent.receive(now,x[ids,1]==y[ids])


def play(agent,stream,until,schedule=None):
    rows=[]
    for t in range(agent.clock,until):
        due(agent,stream,t)
        p,x,_,_=stream[t]
        r=agent.forecast()
        locked=None if schedule is None else np.asarray(schedule[t]['idx'])
        idx=agent.select(p,r,locked)
        new=decide(x[idx],p[idx],agent.k,r[idx])
        out=x[:,0].copy()
        out[idx]=new[:,0]
        other=np.ones(128,bool)
        other[idx]=False
        assert np.array_equal(x[other,0],out[other])
        if agent.mode in ('complete','all_locked'):
            ids=np.arange(128)
        elif agent.mode in ('none_locked','empty'):
            ids=np.array([],dtype=int)
        else:
            ids=idx
        rows.append(agent.record(p,idx,x[ids,1]==x[ids,2],r,new))
    return rows


def flush(agent,stream):
    for t in (64,65):
        due(agent,stream,t)
    assert agent.done==agent.clock==64 and not agent.pending
    return agent.snapshot()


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
