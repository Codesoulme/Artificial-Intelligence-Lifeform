"""Two calibrated regimes with group-specific recurrence and delayed feedback."""
from pathlib import Path
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from cuefit_1349.train import (read,save,digest,SEEDS,fingerprint,pretrained,rounded,
                              Reviewer as Base,signals,deliver,finish,decide,calibrate)
MAIN='group'
ARMS=(MAIN,'global','online','frozen','locked','informed')
GRID=(0.,.005,.01,.02,.04,.08,.16,.32)


def train():
    return dict(seeds=[2761503,2761504],widths=[6,8],count=128,length=64)


def learned(seed):
    cal=calibrate(seed)
    old=read(ROOT.parent/'cuefit_1349'/'results'/f'{seed}.json.gz')
    assert old['cal']==cal
    rng=np.random.default_rng(seed+2100000)
    x=rng.random(65536)
    cue=(rng.random((8,65536))<x).sum(0)
    ok=rng.random(65536)<.9-.4*x
    cal['other']=((1+np.bincount(cue,ok))/(2+np.bincount(cue))).tolist()
    rng=np.random.default_rng(seed+2200000)
    reverse=(rng.random((48,1024))<.03).cumsum(0)%2
    x=rng.random((48,1024,8))
    cue=sum((rng.random(x.shape)<x).astype(int) for _ in range(8))
    ok=rng.random(x.shape)<np.where(reverse[:,:,None],.9-.4*x,.5+.4*x)
    table=np.array([cal['table'][1],cal['other']]).T
    likelihood=np.where(ok[:,:,:,None],table[cue],1-table[cue]).prod(2)
    scores=[]
    for h in GRID:
        state=np.tile([1.,0.],(1024,1))
        for obs in likelihood:
            state=((1-h)*state+h*state[:,::-1])*obs
        scores.append(float(np.log(state.sum(1)).sum()))
    cal.update(scores=scores,hazard=GRID[int(np.argmax(scores))])
    return cal


def phases(u):
    rng=np.random.default_rng(u+100000)
    ids=rng.permutation(4)[:2]
    start=np.full(4,100)
    end=np.full(4,100)
    start[ids]=rng.integers(12,21,size=2)
    end[ids]=rng.integers(40,49,size=2)
    return np.repeat(start,32),np.repeat(end,32)


def world(u,k):
    start,end=phases(u)
    rng=np.random.default_rng(u)
    rate=.16*rng.integers(2,size=128)
    high=rng.integers(2,size=128).astype(bool)
    stream=[]
    for t in range(64):
        cue,p=signals(rng,128)
        changed=(t>=start)&(t<end)
        p[changed,1]=1.4-p[changed,1]
        y=rng.integers(k,size=128)
        ok=rng.random(p.shape)<p
        v=(y[:,None]+(~ok)*rng.integers(1,k,size=(128,3)))%k
        echo=rng.random(128)<np.where(high,.9,.02)
        v[echo,2]=v[echo,1]
        stream.append((p,v,y,echo,cue))
        high^=rng.random(128)<rate
    return stream


class Reviewer(Base):
    def __init__(self,params,k,m,cal,snapshot=None):
        super().__init__(params,k,m,cal,snapshot)
        self.regime=np.tile([1.,0.],(4,1)) if snapshot is None else np.array(snapshot['regime'])

    def snapshot(self):
        return dict(super().snapshot(),regime=self.regime.tolist())

    def move(self,state):
        h=self.cal['hazard']
        return (1-h)*state+h*state[:,::-1]

    def receive(self,now,correct):
        item=self.pending[0]
        if self.mode in ('group','global'):
            q=self.move(self.regime)
            cue=np.array(item['cue'])
            groups=np.array(item['ids'])//32
            table=np.array([self.cal['table'][1],self.cal['other']]).T[cue]
            obs=np.where(correct[:,None],table,1-table)
            if self.mode=='global':
                q*=obs.prod(0)
            else:
                np.multiply.at(q,groups,obs)
            self.regime=q/q.sum(1,keepdims=True)
        super().receive(now,correct)

    def estimate(self,cue,visible=None):
        p=super().estimate(cue)
        if self.mode in ('group','global','informed'):
            q=self.regime
            for _ in range(self.clock+1-self.done):
                q=self.move(q)
            r=visible if self.mode=='informed' else np.repeat(q[:,1],32)
            p[:,1]=(1-r)*p[:,1]+r*np.array(self.cal['other'])[cue[:,1]]
        return p


def play(agent,stream,until,schedule=None,known=None):
    rows=[]
    for t in range(agent.clock,until):
        deliver(agent,stream,t)
        _,x,_,_,cue=stream[t]
        visible=None if known is None else (t>=known[0])&(t<known[1])
        assert (visible is not None)==(agent.mode=='informed')
        p=agent.estimate(cue,visible)
        r=agent.forecast()
        idx=np.array(schedule[t]['idx']) if agent.mode=='locked' else agent.select(p,r,None)
        result=decide(x[idx],p[idx],agent.k,r[idx])
        rec=agent.record(p,idx,x[idx,1]==x[idx,2],r,result)
        agent.pending[-1]['cue']=cue[idx,1].tolist()
        rec['estimate']=rounded(p[:,1]).tolist()
        rows.append(rec)
    return rows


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
