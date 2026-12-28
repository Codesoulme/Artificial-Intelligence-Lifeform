"""Score exact binding recovery, joint correctness and changed/stable pairs."""
from collections import Counter
from pathlib import Path
import sys
import time

import numpy as np
from train import ROOT, MAIN, SIZES, MODES, SEEDS, read, save, digest, world
from probe import tasks


def reference(n,index,task):
    symbols,slots,_ = world(n,index)
    places = slots[np.argsort(symbols)]
    memory,nodes,leaves = task
    rows = np.arange(32)
    current = np.zeros(memory.shape[:2],int)
    variants = np.arange(n+1)[:,None]
    for _ in range(7):
        op = nodes[rows,current]
        current = current*2+1+memory[variants,rows,places[op]]
    leaf = leaves[rows,current-127]
    return places,memory[variants,rows,places[leaf]]


def quality(answer,truth):
    match = (answer==truth)
    changed = truth[1:]!=truth[:1]
    pair = match[1:]&match[:1]
    return dict(joint=int(match.all(axis=0).sum()),changes=int(changed.sum()),
                moved=int((pair&changed).sum()),stable=int((~changed).sum()),
                kept=int((pair&~changed).sum()))


def evaluate(fit,root=ROOT/'results'):
    rows = {}
    for seed in SEEDS:
        raw = read(root/(str(seed)+'.json.gz'))['outputs']
        for key,outputs in raw.items():
            n,index = map(int,key.split('/'))
            places,truth = reference(n,index,tasks(n,index,int(seed)))
            methods = {}
            for name,answer in outputs.items():
                selected = np.argmax(fit['records'][key]['models'][name]['weights'],axis=1)
                miss = selected!=places
                symbols = world(n,index)[0]
                methods[name] = dict(facts=int(miss[symbols[:n]].sum()),ops=int(miss[symbols[n:]].sum()),
                                     exact=int(not miss.any()),**quality(np.asarray(answer),truth))
            rows[f'{seed}/{key}'] = methods
    return rows


def score(rows,fit):
    groups = {}
    checks = {}
    for n in SIZES:
        for name in MODES:
            total = Counter()
            for key,methods in rows.items():
                seed,size,_ = key.split('/')
                if int(size)==n:
                    for metric,count in methods[name].items():
                        if metric not in ('exact','facts','ops') or seed==str(SEEDS[0]):
                            total[metric] += count
            groups[f'{n}/{name}'] = dict(total)
        z = groups[f'{n}/{MAIN}']
        controls = [groups[f'{n}/{m}']['joint'] for m in ('blind','shuffle','reverse')]
        checks[str(n)] = dict(address=z['exact']>=10,joint=z['joint']>=.95*768,beats=z['joint']>max(controls),
                              moved=z['changes']>=64 and z['moved']>=.95*z['changes'],
                              kept=z['kept']>=.95*z['stable'])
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
    print('Scored address transfer',doc['keep'])
