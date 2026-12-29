"""Count error, deferral and cost before new feedback arrives."""
from pathlib import Path
import sys
import time
import numpy as np
from train import ROOT,MAIN,MODES,BRANCHES,SEEDS,read,save,digest,labels


def measures(pred,y,mask):
    commit = (pred!=4)&mask
    wrong = int(((pred!=y)&commit).sum())
    wait = int((mask&~commit).sum())
    return dict(n=int(mask.sum()),answer=int(commit.sum()),wrong=wrong,wait=wait,cost=5*wrong+wait)


def evaluate(fit,root=ROOT/'results'):
    rows = {}
    for seed in SEEDS:
        traces = read(root/f'{seed}.json.gz')['traces']
        truth = {b:labels(seed,b) for b in BRANCHES}
        step = np.arange(384)[:,None]
        for branch in BRANCHES:
            y,focus = truth[branch]
            clash = (truth['change'][0]!=truth['mislead'][0])&(step<96)
            p = np.asarray(traces[branch]['local'])
            q = np.asarray(traces[branch]['accumulate'])
            a,b = p.argmax(-1),q.argmax(-1)
            local = np.where(p.max(-1)>=fit['threshold'],a,4)
            old = np.where(q.max(-1)>=fit['threshold'],b,4)
            outputs = dict(local=local,accumulate=old,always=a,agree=np.where(local==old,local,4),
                          strict=np.where(p.max(-1)>=fit['strict'],a,4))
            for name,pred in outputs.items():
                for label,mask in [('all',np.ones_like(focus)),('clash',clash),('early',(step<96)&focus),
                        ('middle',(step>=96)&(step<192)&focus),('late',(step>=192)&focus),('rest',~focus)]:
                    rows[f'{seed}/{branch}/{name}/{label}'] = measures(pred,y,mask)
    return rows


def score(rows,fit):
    groups,checks = {},{}
    for seed in SEEDS:
        g = {f'{b}/{m}':rows[f'{seed}/{b}/{m}/all'] for b in BRANCHES for m in MODES}
        groups[str(seed)] = g
        def total(k):
            return sum(g[f'{s}/{k}']['cost'] for s in ('change','mislead'))
        checks[str(seed)] = dict(risk=all(total(MAIN)<total(n) for n in ('local','strict','accumulate','always')),
            stable=g['static/agree']['cost']<=g['static/local']['cost']+62,
            coverage=all(rows[f'{seed}/{b}/agree/late']['answer']>=410 for b in ('change','mislead')),
            conflict=rows[f'{seed}/change/agree/clash']['answer']==0)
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
