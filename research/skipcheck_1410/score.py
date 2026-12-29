"""Compare optional and required checks under paired distribution shifts."""
from pathlib import Path
import sys
import time
import numpy as np
from train import ROOT,MAIN,MODES,BRANCHES,SEEDS,read,save,digest,streams,blocks,loss


def evaluate(fit,root=ROOT/'results'):
    rows = {}
    for seed in SEEDS:
        doc = read(root/f'{seed}.json.gz')
        for branch in BRANCHES:
            _,_,cases,_,_,_ = streams(seed,branch)
            truth = np.stack([case[4] for case in cases],axis=-1).reshape(16,384).T
            p = np.asarray(doc[branch]['local'])
            cost = blocks(loss(p,truth))
            for mode in MODES:
                if mode=='oracle':
                    idx = np.where(cost.max(1)>0,cost.argmax(1),-1)
                else:
                    idx = np.asarray(doc[branch]['choices'][mode])
                assert idx.shape==(384,) and ((idx>=-1)&(idx<16)).all()
                chosen = np.where(idx<0,0,cost[np.arange(384),idx])
                for name,s in [('all',slice(None)),('opening',slice(0,48)),('closing',slice(240,None))]:
                    amount = int(chosen[s].sum())
                    calls = int((idx[s]>=0).sum())
                    errors = int((chosen[s]==5).sum())
                    waits = int((chosen[s]==1).sum())
                    raw = int(cost[s].sum())
                    rows[f'{seed}/{branch}/{mode}/{name}'] = dict(before=raw,checks=calls,errors=errors,
                        wait=waits,unused=calls-errors-waits,gross=amount,net4=4*(raw-amount)+calls)
    return rows


def score(rows,fit):
    groups,checks = {},{}
    for seed in SEEDS:
        g = {f'{b}/{m}':rows[f'{seed}/{b}/{m}/all'] for b in BRANCHES for m in MODES}
        groups[str(seed)] = g
        def total(m,key):
            return sum(g[b+'/'+m][key] for b in BRANCHES)
        z = g['static/optional']
        checks[str(seed)] = dict(gain=all(total(MAIN,'net4')<total(m,'net4') for m in ('force','first','low')),
            stable=z['checks']<=96 and z['net4']<=4*z['before'],
            retain=10*total(MAIN,'errors')>=9*total('force','errors'),
            benefit=all(g[b+'/optional']['net4']<4*g[b+'/optional']['before'] for b in BRANCHES[1:]))
    return dict(groups=groups,checks=checks,keep=all(all(v.values()) for v in checks.values()))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    start=time.perf_counter_ns()
    model=read((Path(sys.argv[2]) if len(sys.argv)>1 else ROOT/'results')/'fit.json')
    rows=evaluate(model,Path(sys.argv[2]) if len(sys.argv)>1 else ROOT/'results')
    doc=score(rows,model)
    duration=time.perf_counter_ns()-start
    if len(sys.argv)==1:
        root=ROOT/'results'
        assert rows==read(root/'decisions.json.gz') and doc==read(root/'score.json')
        assert all(digest(root/k)==v for k,v in read(root/'records.json').items())
    else:
        root=Path(sys.argv[1])
        save(root,'decisions.json.gz',rows)
        save(root,'score.json',doc)
        save(root,'score-time.json',dict(ns=duration))
    print('Scored transfer',doc['keep'])
