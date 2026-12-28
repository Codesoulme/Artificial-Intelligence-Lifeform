"""Measure all four memory branches jointly so an unchanged guess cannot pass."""
from pathlib import Path
import sys
import time

import numpy as np
from train import ROOT, SEEDS, STARTS, DEPTHS, read, save, digest
from probe import tasks


def evaluate(fit,root=ROOT/'results'):
    out = {}
    for seed in map(str,SEEDS):
        raw = read(root/(seed+'.json.gz'))
        memory = np.asarray(raw['memory'])
        pairs, indices, panels = tasks(memory[0])
        start, foil = (memory[:,indices,column] for column in pairs.T)
        for family,(path,side) in panels.items():
            directions = memory[:,indices,path+3]
            follows = np.logical_and.accumulate(directions==side,axis=1)
            for depth in DEPTHS:
                answers = np.where(follows[:,depth-1],start,foil)
                changed = answers[1:]!=answers[:1]
                metrics = {}
                for method, outputs in raw['outputs'].items():
                    actual = np.asarray(outputs[family][str(depth)])
                    hit = actual==answers
                    both = hit[1:] & hit[:1]
                    metrics[method] = dict(correct=int(hit.sum()),joint=int(hit.all(axis=0).sum()),
                                           moved=int(both[changed].sum()),held=int(both[~changed].sum()))
                out[f'{seed}/{family}/{depth}'] = dict(truth=answers.tolist(),changed=int(changed.sum()),metrics=metrics)
    return out


def score(rows,fit):
    groups = {key:dict(metrics=r['metrics'],changed=r['changed']) for key,r in rows.items()}
    checks = {}
    target = [5,0,3,2,1,4]
    for key, model in fit['models'].items():
        theta = np.asarray(model['theta'])
        checks[key+'/locations'] = theta[:36].reshape(6,6).argmax(1).tolist()==target
        checks[key+'/direction'] = bool(theta[36]<0<theta[37])
        checks[key+'/deep'] = all(item['metrics']['hard'+key]['joint']==48 for item in groups.values())
        checks[key+'/soft'] = all(item['metrics']['soft'+key]['joint']==48
                                  for name,item in groups.items() if int(name.split('/')[-1])<=4)
    for method in ['initial','shuffled']:
        checks[method+'/control'] = all(item['metrics'][method]['joint']<48
                                        for name,item in groups.items() if name.endswith('/1024'))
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
    print('Checked counterfactual chains',doc['keep'])
