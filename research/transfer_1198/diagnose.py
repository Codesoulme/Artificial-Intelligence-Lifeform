"""One post-hoc diagnosis of score changes, without fitting or executing a learner."""
import argparse
import json
import math
from pathlib import Path
import statistics
from score import load


def ce(z, y):
    return math.log(sum(math.exp(v-z[y]) for v in z))


def paired(cases, method, reference):
    rows = []
    for case in cases:
        world = case['world']
        main, control = [case['results'][m]['snapshots'][-1]['new'] for m in (method,reference)]
        for i,(a,b,q,target) in enumerate(zip(main,control,world['test'],world['labels'],strict=True)):
            winner = b.index(max(b))
            next_winner = a.index(max(a))
            gap = b[winner]-sorted(b)[-2]
            drift = [x-y for x,y in zip(a,b,strict=True)]
            width = max(drift)-min(drift)
            residual = a[winner]-max(v for j,v in enumerate(a) if j!=winner)
            assert residual >= gap-width-1e-10
            if width < gap:
                assert winner == next_winner
            rows.append(dict(seed=world['seed'],item=i,question=q,label=target,before=winner,after=next_winner,
                             oldRule=q[1]-24,gap=gap,width=width,residual=residual,loss=ce(a,target)-ce(b,target)))
    missed = [r for r in rows if r['before']!=r['label']]
    return dict(n=len(rows), nonzero=sum(r['width']>0 for r in rows),
                changed=sum(r['before']!=r['after'] for r in rows),
                oldMatch=sum(r['oldRule']==r['after'] for r in rows),
                oldRight=sum(r['oldRule']==r['label'] for r in rows),
                bounded=sum(r['width']<r['gap'] for r in rows),
                smallestGap=min(r['gap'] for r in rows), largestWidth=max(r['width'] for r in rows),
                residual=min(r['residual'] for r in rows),
                meanLoss=statistics.mean(r['loss'] for r in rows), wrong=len(missed),
                improved=sum(r['loss']<0 for r in missed),
                fixed=sum(r['after']==r['label'] for r in missed),
                example=next((r for r in missed if r['loss']<0 and r['after']!=r['label']),None))


def analyze(root):
    reports=[]
    for b in (0,1):
        cases=sum([load(root/f'b{b}s{s}/trace.json.gz')['cases'] for s in (0,1)],[])
        pairs=[('joint','off'),('inplace','frozen'),('fast','frozen'),('sgd','frozen'),('joint','frozen')]
        all_steps={}
        for method in ('joint','inplace','fast','off','sgd'):
            counts=[]
            for k in range(6):
                changed=0
                for c in cases:
                    predictions=[c['results'][m]['snapshots'][k]['new'] for m in (method,'frozen')]
                    changed+=sum(a.index(max(a))!=b0.index(max(b0)) for a,b0 in zip(*predictions,strict=True))
                counts.append(changed)
            all_steps[method]=counts
        known5=sum(v==1 for c in cases for v in c['world']['possibilities'][4])
        reports.append(dict(batch=b,known5=known5,flips=all_steps,
                            pairs={a+'-'+r:paired(cases,a,r) for a,r in pairs}))
    return reports


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser();cli.add_argument('folder',type=Path)
    print(json.dumps(analyze(cli.parse_args().folder),indent=2,allow_nan=False))
