"""Separate missed changes and collateral edits from the correctness of individual answers."""
from collections import Counter
from pathlib import Path
import sys
import time

import numpy as np
from train import ROOT, MAIN, SEEDS, MODES, SIDES, read, save, digest, episode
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


def evaluate(fit,root=ROOT/'results'):
    rows = {}
    for seed in SEEDS:
        raw = read(root/(str(seed)+'.json.gz'))['results']
        for index,record in enumerate(fit['records']):
            layouts,_,labels = episode(index)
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
                    facts=int(np.sum(layouts[k,:12]!=picked['balanced'][:12])),
                    possible=int(np.array_equal(layouts[k,:12],picked['balanced'][:12]) and
                                 all(slot in edge for slot,edge in zip(layouts[k,12:],update['edges'],strict=True))),
                    asked=int(bool(update['policies'][MAIN]['log'])),
                    random_asked=int(bool(update['policies']['random']['log'])),
                    hidden=int(k!=0 and np.array_equal(labels[k],labels[0])),
                    retrieved=int(np.array_equal(picked['direct'],layouts[0])))
    return rows


def score(rows,fit):
    groups,checks = {},{}
    singles = [z for key,z in rows.items() if key.startswith(str(SEEDS[0])+'/')]
    assert len(singles)==96 and all(z['asked']==z['random_asked'] for z in singles)
    questions = sum(z['asked'] for z in singles)
    available = sum(z['possible'] for z in singles)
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
    harm = {m:sum(groups[f'{s}/{m}']['damaged'] for s in SIDES[1:]) for m in MODES}
    checks.update(replay=fit['diagnostic']['recovered'],queried=questions>0,protected=harm[MAIN]<=harm['pair'],
                  advantage=sums[MAIN]>max(sums[m] for m in ('quiet','random','pair','balanced')))
    return dict(groups=groups,checks=checks,sums=sums,available=available,questions=questions,
                keep=all(checks.values()))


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
    print('Scored expanded assignments',doc['keep'])
