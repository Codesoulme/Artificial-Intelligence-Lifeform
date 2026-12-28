"""Calibrate noisy evidence and adapt one source from delayed selective receipts."""
from pathlib import Path
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from utility_1348.train import (read,save,digest,SEEDS,fingerprint,pretrained,rounded,
                                Reviewer as Base)
from pending_1347.train import decide
MAIN='online'
ARMS=(MAIN,'frozen','mean','locked','ideal')
CASES=('steady','reverse')


def train():
    return dict(seeds=[2761493,2761494],widths=[6,8],count=128,length=64)


def signals(rng,n):
    x=rng.random((n,3))
    cue=(rng.random((8,n,3))<x).sum(0)
    return cue,[.75,.50,.50]+x*[.125,.40,.40]


def calibrate(seed):
    rng=np.random.default_rng(seed+1900000)
    cue,p=signals(rng,65536)
    ok=rng.random(p.shape)<p
    table=[]
    for j in range(3):
        count=np.bincount(cue[:,j],minlength=9)
        wins=np.bincount(cue[:,j],ok[:,j],minlength=9)
        table.append(((wins+1)/(count+2)).tolist())
    return dict(table=table,mean=((ok.sum(0)+1)/65538).tolist())


def world(u,k,case):
    rng=np.random.default_rng(u)
    rate=.16*rng.integers(2,size=128)
    high=rng.integers(2,size=128).astype(bool)
    stream=[]
    for t in range(64):
        cue,p=signals(rng,128)
        if case=='reverse' and t>=32:
            p[:,1]=1.4-p[:,1]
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
        super().__init__(params,k,m,snapshot)
        self.cal=cal
        self.wins=np.zeros(9) if snapshot is None else np.array(snapshot['wins'])
        self.total=np.zeros(9) if snapshot is None else np.array(snapshot['total'])

    def snapshot(self):
        return dict(super().snapshot(),wins=self.wins.tolist(),total=self.total.tolist())

    def receive(self,now,correct):
        cue=self.pending[0]['cue']
        super().receive(now,correct)
        if self.mode==MAIN:
            self.wins=.85*self.wins+np.bincount(cue,correct,minlength=9)
            self.total=.85*self.total+np.bincount(cue,minlength=9)

    def estimate(self,cue):
        if self.mode=='mean':
            return np.tile(self.cal['mean'],(128,1))
        table=np.array(self.cal['table'])
        if self.mode==MAIN:
            table[1]=(table[1]*8+self.wins)/(8+self.total)
        return table[np.arange(3),cue]


def deliver(agent,stream,t):
    if t>=2:
        _,x,y,_,_=stream[t-2]
        ids=agent.pending[0]['ids']
        agent.receive(t,x[ids,1]==y[ids])


def play(agent,stream,until,schedule=None):
    rows=[]
    for t in range(agent.clock,until):
        deliver(agent,stream,t)
        true,x,_,_,cue=stream[t]
        p=true if agent.mode=='ideal' else agent.estimate(cue)
        r=agent.forecast()
        idx=np.array(schedule[t]['idx']) if agent.mode=='locked' else agent.select(p,r,None)
        result=decide(x[idx],p[idx],agent.k,r[idx])
        rec=agent.record(p,idx,x[idx,1]==x[idx,2],r,result)
        agent.pending[-1]['cue']=cue[idx,1].tolist()
        rec['estimate']=rounded(p[:,1]).tolist()
        rows.append(rec)
    return rows


def finish(agent,stream):
    for t in (64,65):
        deliver(agent,stream,t)
    assert not agent.pending and agent.done==agent.clock==64 and agent.received==2048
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
