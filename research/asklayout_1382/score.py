"""Separate coverage, joint correctness, binding errors and return to old contexts."""
from pathlib import Path
import sys
import time

import numpy as np
from train import ROOT, read, save, digest, COUNT, MAIN, MODES, DEPTHS, SEEDS, synthesize
from probe import scene_for, cases, generate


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


def addresses(scene):
    result = np.empty(6,dtype=int)
    result[scene['symbols']] = scene['slots']
    return result


def measure(actual,expected):
    if actual is None:
        return dict(answered=0, joint=0, wrong=0)
    match = np.hstack([expected[d]==np.asarray(actual[d]) for d in expected])
    return dict(answered=match.shape[1],joint=int(match.all(axis=0).sum()),wrong=int((~match).sum()))


def evaluate(fit,root=ROOT/'results'):
    results = {}
    for seed in SEEDS:
        raw = read(root/(str(seed)+'.json.gz'))
        for index,outputs in enumerate(raw['results']+[raw['old']]):
            scene = scene_for(index)
            states = cases(index,scene)
            truth = {}
            for depth in DEPTHS:
                tree = generate(int(seed)+70000,index,depth,scene['symbols'])
                truth[str(depth)] = reference(states,tree,addresses(scene))
            metrics = {name:measure(value,truth) for name,value in outputs.items()}
            results[f'{seed}/{index}'] = dict(metrics=metrics,
                retained=outputs['before']==outputs['after'] if index==COUNT else outputs['immediate']==outputs[MAIN])
    return results


def score(rows,fit):
    groups = {}
    for method in (MAIN,'ordered','latest','frozen'):
        cases = [case['metrics'][method] for key,case in rows.items() if not key.endswith('/'+str(COUNT))]
        totals = {k:sum(case[k] for case in cases) for k in cases[0]}
        if method in MODES:
            bindings = [entry['updates'][method] for entry in fit['records']]
            wrong = 0
            for index,record in enumerate(bindings):
                if record['binding'] is not None:
                    scene,_,_ = synthesize(index)
                    wrong += int(record['binding']!=addresses(scene).tolist())
            totals.update(bound=sum(r['binding'] is not None for r in bindings),errors=wrong,
                          questions=sum(len(r['log']) for r in bindings))
        groups[method] = totals
    active,ordered = groups[MAIN],groups['ordered']
    checks = dict(complete=active['bound']==COUNT and active['errors']==0 and active['joint']==COUNT*96,
                  budget=active['questions']<ordered['questions'] and active['bound']>ordered['bound'],
                  retention=all(case['retained'] for case in rows.values()) and
                            all(rows[f'{seed}/{COUNT}']['metrics']['after']['joint']==48 for seed in SEEDS),
                  benefit=all(active['joint']>groups[m]['joint'] for m in ('ordered','frozen','latest')))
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
    print('Scored selective binding and recall',doc['keep'])
