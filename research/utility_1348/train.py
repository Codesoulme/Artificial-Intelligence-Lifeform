"""One-step value of a delayed review with selective memory access."""
from pathlib import Path
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from pending_1347.train import (read,save,digest,SEEDS,fingerprint,world,pretrained,rounded,
                                Reviewer as Base,play,flush,features)
MAIN='cost'
ARMS=(MAIN,'explore','legacy','base_old','blank','cost_blind','legacy_blind','blank_read')
LINK={'cost_blind':MAIN,'legacy_blind':'legacy','blank_read':'blank'}
BLIND=('base_old','blank','cost_blind','legacy_blind')


def train():
    return dict(seeds=[2761483,2761484],widths=[6,8],count=128,length=64)


def benefit(p,r,k):
    a,b,c=p.T
    labels=np.arange(k)
    prior=np.where(labels==0,a[:,None],(1-a[:,None])/(k-1))
    cost=np.zeros(len(r))
    total=np.zeros(len(r))
    for u,v,count in [(0,0,1),(0,1,k-1),(1,0,k-1),(1,1,k-1),(1,2,(k-1)*(k-2))]:
        bmass=np.where(labels==u,b[:,None],(1-b[:,None])/(k-1))
        cmass=np.where(labels==v,c[:,None],(1-c[:,None])/(k-1))
        mass=prior*bmass*((1-r[:,None])*cmass+r[:,None]*(u==v))
        w=mass.sum(1)
        peak=mass.max(1)
        answer=rounded(peak/w)>=7500000
        cost+=count*np.where(answer,4*(w-peak),w)
        total+=count*w
    assert np.max(abs(total-1))<1e-12
    return 4*(1-a)-cost


class Reviewer(Base):
    def forecast(self):
        if self.mode in BLIND:
            return np.full(128,self.base.sum(0)@np.array([self.params['z']['l'],self.params['z']['h']]))
        return super().forecast()

    def select(self,p,r,locked):
        if self.mode in LINK:
            return locked.copy()
        if self.mode in ('legacy','base_old'):
            return super().select(p,r,locked)
        rank=np.argsort(-rounded(benefit(p,r,self.k)),kind='stable')
        if self.mode=='explore':
            fixed=np.arange(4)+4*(self.clock%32)
            return np.r_[fixed,rank[~np.isin(rank,fixed)][:28]]
        return rank[:32]


def schedule(records,m,field):
    return records[LINK[m]][field] if m in LINK else None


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
