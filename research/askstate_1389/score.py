"""Check all memory writes, retrieval outcomes and held-out answers."""
from collections import Counter
from pathlib import Path
import sys
import time

import numpy as np
from train import ROOT,SEEDS,read,save,digest,MAIN,MODES,SIDES,tasks,episode,previous


def top(step, index):
    return np.asarray(step['reads'][index]['score'])[:6].sum(1).argmax(1).tolist()


def inspect(step, index, target):
    n = len(target)
    row = step['reads'][index]
    guess = top(step, index)[:n]
    stats = step['stats'][index]
    faults = sum(x != y for x, y in zip(guess, target, strict=True))
    faults += int(guess != row['reverse'][:n] or max(row['scoreGap'], row['coverGap']) > 1e-6)
    faults += sum(float(np.mean(x)) <= .99 for x in row['coverage'][:n])
    assert set(stats) == {'m2.', 'm4.'}
    for z in stats.values():
        faults += int(z['rank'] != n or max(z['current'], z['spill']) > 1e-6)
    return faults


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
        data = read(root/(str(seed)+'.json.gz'))
        for j,rec in enumerate(fit['records']):
            slot_values = []
            faults = 0
            for step in data['steps']:
                slot_values.append(step['values'][j])
                faults += inspect(step,j,slot_values)
            branch = data['branch']
            slot_values[0] = branch['values'][j]
            faults += inspect(branch,j,slot_values)
            layout = (episode if j else previous)(rec['index'])[0][SIDES.index(rec['side'])]
            truth = descend(tasks(rec['index'],j,int(seed)),layout)
            result = data['results'][j]
            metrics = {}
            for name,path in result['routes'].items():
                k = path['choice']
                output = result['outputs'][name]
                right = k is not None and np.array_equal(rec['tables'][k],layout)
                joint = 0 if output is None else int((truth==np.asarray(output)).all(0).sum())
                metrics[name] = dict(exact=int(right),wrong=int(k is not None and not right),
                                     abstain=int(k is None),joint=joint,asked=len(path['log']))
            active = result['routes'][MAIN]
            after = branch['routes'][j]['choice']
            changed = int(active['choice'] is not None and active['choice']!=after)
            match = int(active==result['routes']['direct'] and result['outputs'][MAIN]==result['outputs']['direct'])
            rows[f'{seed}/{j}'] = dict(metrics=metrics,changed=changed,match=match,faults=faults)
    return rows


def score(rows,fit):
    groups = {}
    checks = {}
    for seed in SEEDS:
        pieces = [rows[f'{seed}/{j}'] for j in range(8)]
        totals = {name:Counter() for name in MODES}
        for r in pieces:
            for name,counts in r['metrics'].items():
                totals[name].update(counts)
        totals.update({k:sum(x[k] for x in pieces) for k in ('match','changed','faults')})
        groups[str(seed)] = totals
        z = totals[MAIN]
        checks[str(seed)] = dict(memory=totals['faults']==0 and totals['changed']==6 and totals['match']==8,
                                  correct=z['exact']==6 and z['abstain']==2 and z['wrong']==0 and z['joint']==192,
                                  gain=z['exact']>max(totals['random']['exact'],totals['single']['exact']))
    return dict(groups=groups,checks=checks,keep=all(all(z.values()) for z in checks.values()))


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
    print('Scored fast-state control',doc['keep'])
