"""Frozen two-by-two schedule and readout experiment on fresh worlds."""
from pathlib import Path
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from regimes_1350.train import (read,save,digest,SEEDS,fingerprint,pretrained,rounded,
                               world,phases,Reviewer,deliver,finish,decide)
MAIN='GG'
ARMS=('GG','GF','FG','FF','O')


def train():
    return dict(seeds=[3761510,4761510],widths=[6,8],count=16)


def frozen(seed):
    params=pretrained(seed)
    snapshot=read(ROOT.parent/'regimes_1350'/'results'/f'{seed}.json.gz')
    assert fingerprint(params)==snapshot['params']
    return params,snapshot['cal']


def run_schedule(params,cal,k,data,pick):
    group=Reviewer(params,k,'group' if pick!='O' else 'online',cal)
    normal=Reviewer(params,k,'frozen',cal) if pick!='O' else None
    agents={'G':group,'F':normal} if normal else {'O':group}
    records=[]
    for t in range(64):
        _,x,_,_,cue=data[t]
        for agent in agents.values():
            deliver(agent,data,t)
        chooser=agents[pick]
        r=chooser.forecast()
        idx=chooser.select(chooser.estimate(cue),r,None)
        rec=dict(idx=idx.tolist())
        for name,agent in agents.items():
            assert np.array_equal(r,agent.forecast())
            p=agent.estimate(cue)
            answer=decide(x[idx],p[idx],k,r[idx])
            agent.record(p,idx,x[idx,1]==x[idx,2],r,answer)
            agent.pending[-1]['cue']=cue[idx,1].tolist()
            rec[name]=answer[:,0].tolist()
            if pick=='G':
                rec[name+'p']=rounded(p[:,1]).tolist()
        if pick=='G':
            state=group.regime
            for _ in range(t+1-group.done):
                state=group.move(state)
            rec['regime']=(state[:,1]>=.5).astype(int).tolist()
        records.append(rec)
    for agent in agents.values():
        finish(agent,data)
    return records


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
