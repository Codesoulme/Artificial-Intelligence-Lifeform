"""Joint four-state coverage and mistaken reuse on paired layouts."""
from pathlib import Path
import sys
import time
from collections import Counter

import numpy as np
from train import ROOT, read, save, digest, MAIN, MODES, DEPTHS, SEEDS, paired_layouts
from probe import cases, generate


def reference(memory, tree, mapping):
    nodes, leaves = tree
    position = np.zeros(memory.shape[:2], dtype=int)
    rows = np.arange(len(nodes))
    for _ in range(leaves.shape[1].bit_length()-1):
        operation = nodes[rows,position]
        direction = memory[np.arange(4)[:,None],rows,mapping[operation]]
        position = position*2+1+direction
    symbol = leaves[rows,position-nodes.shape[1]]
    return memory[np.arange(4)[:,None],rows,mapping[symbol]]


def measure(actual,expected):
    if actual is None:
        return dict(answered=0, joint=0, wrong=0)
    match = np.hstack([expected[d]==np.asarray(actual[d]) for d in expected])
    return dict(answered=match.shape[1],joint=int(match.all(axis=0).sum()),wrong=int((~match).sum()))


def evaluate(fit, root=ROOT/'results'):
    rows = {}
    for seed in SEEDS:
        data = read(root/(str(seed)+'.json.gz'))
        for index,pair in enumerate(data['results']):
            scene,original,changed = paired_layouts(index,fit['known'])
            memory = cases(index,scene)
            labels = []
            for side,layout in enumerate((original,changed)):
                expected = {}
                for depth in DEPTHS:
                    tree = generate(int(seed)+80000,index,depth,scene['symbols'])
                    expected[str(depth)] = reference(memory,tree,np.asarray(layout))
                labels.append(np.hstack(list(expected.values())))
                rows[f'{seed}/{index}/{side}'] = {mode:measure(actual,expected) for mode,actual in pair[side].items()}
            assert np.any(labels[0]!=labels[1])
    return rows


def score(rows,fit):
    groups = {}
    for mode in MODES:
        for side in range(2):
            totals = Counter(questions=0,correct=0,misbound=0,unresolved=0,answered=0,joint=0,wrong=0)
            for index,record in enumerate(fit['records']):
                layout = paired_layouts(index,fit['known'])[1+side]
                action = record['paths'][side][mode]
                picked = action['binding']
                totals['questions'] += len(action['log'])
                totals['correct'] += int(picked==layout)
                totals['misbound'] += int(picked is not None and picked!=layout)
                totals['unresolved'] += int(picked is None)
                for seed in SEEDS:
                    totals.update(rows[f'{seed}/{index}/{side}'][mode])
            groups[f'{mode}/{side}'] = dict(totals)
    old,new = groups[MAIN+'/0'],groups[MAIN+'/1']
    checks = dict(safe=not (old['misbound'] or new['misbound'] or old['wrong'] or new['wrong']),
                  full=old['joint']==new['joint']==2304,
                  saved=old['questions']<groups['uniform/0']['questions'],
                  total=old['questions']+new['questions']<=sum(groups[f'uniform/{k}']['questions'] for k in (0,1)))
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
    print('Checked anonymous revisits',doc['keep'])
