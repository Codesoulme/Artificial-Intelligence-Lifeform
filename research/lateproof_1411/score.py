"""No retroactive credit. Count rescued and damaged predictions against the original responses."""
from pathlib import Path
import sys
import time
import numpy as np
from train import ROOT,MAIN,MODES,BRANCHES,SEEDS,read,save,digest,streams,review


def evaluate(fit,root=ROOT/'results'):
    rows = {}
    for seed in SEEDS:
        log = read(root/f'{seed}.json.gz')
        for b in BRANCHES:
            _,_,events,_,_,_ = streams(seed,b)
            truth = np.stack([case[4] for case in events],axis=-1).reshape(16,384).T
            when = np.array(fit['schedule'][str(seed)][b]).reshape(24,16)
            mask = when[:,None,:]==np.arange(16)[None,:,None]
            raw = np.asarray(log[b]['none']['pred'])
            for m in MODES:
                predicted = np.asarray(log[b][m]['pred'])
                abstain = predicted==4
                right = predicted==truth
                wrong = ~right&~abstain
                reply = review(seed,truth.reshape(24,16,16),m in ('noisy','append_bad'))
                checks = int(mask.sum()) if m!='none' else 0
                delivered = int(mask[:22].sum()) if checks else 0
                bad = int(((reply!=truth.reshape(24,16,16))&mask)[:22].sum())
                error,wait = int(wrong.sum()),int(abstain.sum())
                rows[f'{seed}/{b}/{m}'] = dict(checks=checks,delivered=delivered,bad=bad,
                    wrong=error,wait=wait,saved=int(((raw!=truth)&right).sum()),
                    lost=int(((raw==truth)&~right).sum()),cost=5*error+wait,net4=4*(5*error+wait)+checks)
    return rows


def score(rows,fit):
    groups,checks = {},{}
    for seed in SEEDS:
        g = {b+'/'+m:rows[f'{seed}/{b}/{m}'] for b in BRANCHES for m in MODES}
        groups[str(seed)] = g
        def total(m,k):
            return sum(g[b+'/'+m][k] for b in BRANCHES)
        checks[str(seed)] = dict(clean=total(MAIN,'net4')<total('none','net4'),
            robust=total('noisy','net4')<total('none','net4'),
            compare=total(MAIN,'net4')<=total('append','net4') and total('noisy','net4')<=total('append_bad','net4'),
            stable=all(g[b+'/'+m]['cost']<=g[b+'/none']['cost']+10 for b in ('change','static') for m in (MAIN,'noisy')))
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
