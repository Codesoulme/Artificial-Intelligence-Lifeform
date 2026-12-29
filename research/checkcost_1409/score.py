"""Price each independent verification at one quarter of a deferral."""
from pathlib import Path
import sys
import time
import numpy as np
from train import ROOT,MAIN,MODES,BRANCHES,SEEDS,read,save,digest,inputs,blocks,loss


def evaluate(fit,root=ROOT/'results'):
    rows = {}
    for seed in SEEDS:
        doc = read(root/f'{seed}.json.gz')
        for branch in BRANCHES:
            fast,_,_,truth = inputs(seed,branch)
            cost = blocks(loss(fast,truth))
            for mode in MODES:
                idx = np.asarray(doc[branch]['choices'][mode])
                assert idx.shape==(384,) and ((idx>=0)&(idx<16)).all()
                saved = cost[np.arange(384),idx]
                assert saved.tolist()==doc[branch]['saved'][mode]
                for key,s in [('all',slice(None)),('early',slice(0,96)),('late',slice(96,None))]:
                    chosen = saved[s]
                    raw,total = int(cost[s].sum()),int(chosen.sum())
                    rows[f'{seed}/{branch}/{mode}/{key}'] = dict(before=raw,checks=len(chosen),
                        errors=int((chosen==5).sum()),wait=int((chosen==1).sum()),unused=int((chosen==0).sum()),
                        gross=total,net4=4*(raw-total)+len(chosen))
    return rows


def score(rows,fit):
    groups,checks = {},{}
    for seed in SEEDS:
        g = {f'{b}/{m}':rows[f'{seed}/{b}/{m}/all'] for b in BRANCHES for m in MODES}
        groups[str(seed)] = g
        def combined(m):
            return sum(g[f'{b}/{m}']['net4'] for b in ('change','mislead'))
        checks[str(seed)] = dict(improve=all(combined(MAIN)<combined(m) for m in ('random','uncertain','first')),
            cost=all(g[b+'/risk']['net4']<4*g[b+'/risk']['before'] for b in ('change','mislead')),
            overall=sum(g[b+'/risk']['net4']-4*g[b+'/risk']['before'] for b in BRANCHES)<0)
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
