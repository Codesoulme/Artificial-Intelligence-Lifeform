"""Separate missed changes and collateral edits from the correctness of individual answers."""
from collections import Counter
from pathlib import Path
import sys
import time

import numpy as np
from train import ROOT, MAIN, SEEDS, MODES, SIDES, read, save, digest, episode, predict, pool
from probe import tasks


def descend(task,layout):
    memory,nodes,leaves = task
    branches = np.arange(13)[:,None]
    rows = np.arange(32)
    pointer = np.zeros((13,32),int)
    for _ in range(7):
        symbol = nodes[rows,pointer]
        pointer = 2*pointer+1+memory[branches,rows,layout[symbol]]
    return memory[branches,rows,layout[leaves[rows,pointer-127]]]


def count_draws(update,layout,gates,menu):
    pair = np.array([update['selected'][m] for m in ('balanced','repair')])
    y = predict(layout[None,:],menu,gates)
    a,b = predict(pair,menu,gates)==y
    fallback = update['policies']['active']['errors']
    return int(np.where(a==b,int(fallback[1]<fallback[0]),b).sum())


def evaluate(fit,root=ROOT/'results'):
    rows = {}
    for seed in SEEDS:
        raw = read(root/(str(seed)+'.json.gz'))['results']
        for index,record in enumerate(fit['records']):
            layouts,_,labels = episode(index)
            menu,_ = pool(index)
            task = tasks(index,int(seed))
            old = descend(task,layouts[0])
            for k,side in enumerate(SIDES):
                expected = descend(task,layouts[k])
                changed = old!=expected
                update = record['updates'][side]
                picked = update['selected']
                metrics = {}
                for name,table in picked.items():
                    error = layouts[k]!=table
                    ok = expected==np.asarray(raw[index][side][name])
                    both = ok & (old==np.asarray(raw[index]['same'][name]))
                    metrics[name] = dict(duplicates=24-len(set(table)),exact=int(not error.any()),joint=int(ok.all(0).sum()),
                        missed=int((error & (layouts[k]!=layouts[0])).sum()),
                        damaged=int((error & (layouts[k]==layouts[0])).sum()),
                        changes=int(changed.sum()),stable=int((~changed).sum()),
                        moved=int((both&changed).sum()),kept=int((both&~changed).sum()))
                rows[f'{seed}/{index}/{side}'] = dict(metrics=metrics,
                    repair_draws=count_draws(update,layouts[k],np.asarray(fit['gates']),menu),
                    asked=int(bool(update['policies']['active']['log'])),
                    random_asked=int(bool(update['policies']['random']['log'])),
                    hidden=int(k!=0 and np.array_equal(labels[k],labels[0])),
                    retrieved=int(np.array_equal(picked['direct'],layouts[0])))
    return rows


def score(rows,fit):
    groups,checks = {},{}
    available = missed = questions = random_total = 0
    for key,row in rows.items():
        m = row['metrics']
        if not key.endswith('/same'):
            count = row['repair_draws']
            random_total += (256-count)*m['balanced']['joint'] + count*m['repair']['joint']
        if key.startswith(str(SEEDS[0])+'/'):
            assert row['asked']==row['random_asked']
            questions += row['asked']
            possible = max(m[n]['exact'] for n in ('balanced','repair'))
            available += possible
            missed += possible-m['active']['exact']
    for side in SIDES:
        for name in MODES:
            total = Counter()
            for key,row in rows.items():
                if not key.endswith('/'+side):
                    continue
                first = key.startswith(str(SEEDS[0])+'/')
                for metric,value in row['metrics'][name].items():
                    if first or metric not in ('exact','missed','damaged','duplicates'):
                        total[metric] += value
                if first:
                    total.update({k:row[k] for k in ('retrieved','hidden')})
            groups[f'{side}/{name}'] = dict(total)
        result = groups[side+'/'+MAIN]
        if side=='same':
            checks[side] = result['exact']==24 and result['joint']==1536
        else:
            checks[side] = bool(result['exact']>=20 and result['joint']>=.95*1536 and
                result['changes'] and result['stable'] and result['moved']>=.95*result['changes']
                and result['kept']>=.95*result['stable'])
    sums = {m:sum(groups[f'{s}/{m}']['joint'] for s in SIDES[1:]) for m in MODES}
    checks['found'] = missed==0
    checks['queried'] = questions>0
    checks['advantage'] = (sums[MAIN]>max(sums['random'],sums['quiet']) and sums[MAIN]*256>random_total
                           and sums[MAIN]>=max(sums['repair'],sums['balanced']))
    return dict(groups=groups,checks=checks,sums=sums,available=available,missed=missed,
                questions=questions,random_total=random_total,keep=all(checks.values()))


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
    print('Scored one question',doc['keep'])
