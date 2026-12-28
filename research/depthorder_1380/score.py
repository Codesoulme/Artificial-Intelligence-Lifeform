"""Judge schedule reliability by full retention on all 48 four-way interventions."""
from pathlib import Path
import sys
import time

import numpy as np
from train import ROOT, read, digest, save, METHODS, MAIN, STARTS, DEPTHS, SEEDS
from probe import panel


def evaluate(fit, root=ROOT/'results'):
    rows = {}
    for seed in map(str,SEEDS):
        raw = read(root/(seed+'.json.gz'))
        memory = np.array(raw['memory'])
        for depth in DEPTHS:
            people,start,ops,foils,sides = panel(memory,depth)
            correct = memory[:,people,start]
            for op,alternative,side in zip(ops,foils,sides,strict=True):
                follows = memory[:,people,op+3] == side
                correct = np.where(follows,correct,memory[:,people,alternative])
            change = correct[1:]!=correct[:1]
            outcomes = {}
            for method,group in raw['outputs'][str(depth)].items():
                outcomes[method] = {}
                for key,answers in group.items():
                    matches = correct==np.array(answers)
                    both = matches[1:] & matches[:1]
                    outcomes[method][key] = dict(joint=int(matches.all(0).sum()),moved=int(both[change].sum()),
                                                  held=int(both[~change].sum()))
            rows[seed+'/'+str(depth)] = dict(answers=correct.tolist(),changed=int(change.sum()),scores=outcomes)
    return rows


def score(rows, fit):
    groups = {}
    for method in METHODS:
        passed, mapped = [], []
        counts = {}
        for seed in map(str,STARTS):
            theta = fit['models'][method][seed]['theta']
            if np.array(theta[:36]).reshape(6,6).argmax(1).tolist()==[5,0,3,2,1,4] and theta[36]<0<theta[37]:
                mapped.append(seed)
            counts[seed] = sum(case['scores'][method][seed]['joint'] for case in rows.values())
            if counts[seed] == 48*len(rows):
                passed.append(seed)
        groups[method] = dict(passed=passed,mapped=mapped,totals=counts)
    checks = dict(coverage=all(48<=case['changed']<=96 for case in rows.values()),
                  complete=len(groups[MAIN]['passed'])==12,located=len(groups[MAIN]['mapped'])==12,
                  advantage=all(len(groups[MAIN]['passed'])>len(groups[m]['passed']) for m in METHODS if m!=MAIN))
    return dict(groups=groups,checks=checks,keep=all(checks.values()))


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
    print('Checked depth curricula',doc['keep'])
