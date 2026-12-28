"""Calculate held-out joint accuracy per world and audit sensitivity to schedule choice."""
from pathlib import Path
import sys
import time

import numpy as np
from train import ROOT, read, save, digest, SEEDS, METHODS, MAIN, DEPTHS
from probe import generate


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


def evaluate(fit, root=ROOT/'results'):
    out = {}
    for seed in SEEDS:
        raw = read(root/(str(seed)+'.json.gz'))
        for name,panel in raw['panels'].items():
            scene = fit['worlds'][name]['scene']
            mapping = addresses(scene)
            for depth in DEPTHS:
                tree = generate(int(seed),int(name),depth,scene['symbols'])
                truth = reference(np.array(panel['states']),tree,mapping)
                moved = truth[1:]!=truth[:1]
                metrics = {}
                for method,values in panel['results'][str(depth)].items():
                    correct = truth==np.array(values)
                    paired = correct[:1]&correct[1:]
                    metrics[method] = dict(joint=int(correct.all(0).sum()),changed=int(paired[moved].sum()),
                                           stable=int(paired[~moved].sum()))
                out[f'{seed}/{name}/{depth}'] = dict(expected=truth.tolist(),changed=int(moved.sum()),metrics=metrics)
    return out


def score(rows,fit):
    groups = {}
    for method in METHODS:
        passed,located,counts = [],[],{}
        for name,entry in fit['worlds'].items():
            theta = entry['models'][method]['theta']
            mapping = np.array(theta[:36]).reshape(6,6).argmax(1)
            if np.array_equal(mapping,addresses(entry['scene'])) and theta[36]<0<theta[37]:
                located.append(int(name))
            count = sum(r['metrics'][method]['joint'] for key,r in rows.items() if key.split('/')[1]==name)
            counts[name] = count
            if count==192:
                passed.append(int(name))
        groups[method] = dict(passed=sorted(passed),located=sorted(located),counts=counts)
    size = len(groups[MAIN]['passed'])
    checks = dict(coverage=all(0<case['changed']<72 for case in rows.values()),
                  complete=size==len(groups[MAIN]['located'])==16,
                  advantage=all(size>len(groups[m]['passed']) for m in METHODS if m!=MAIN))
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
    print('Scored randomized layouts',doc['keep'])
