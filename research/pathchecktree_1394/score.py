"""Test fixed question schedules on unseen permutations and fact changes."""
from collections import Counter
from itertools import combinations
from pathlib import Path
import sys
import time

import numpy as np
from train import ROOT,MAIN,SEEDS,MODES,archive,read,save,digest,variants
from probe import answer,questions,construct


def tests(table,target):
    extra = []
    for a,b,c in combinations(range(12,24),3):
        for order in ((b,c,a),(c,a,b)):
            alt = table.copy()
            alt[a],alt[b],alt[c] = [table[i] for i in order]
            extra.append(alt)
    for a,b in combinations(range(12),2):
        alt = table.copy()
        alt[a],alt[b] = alt[b],alt[a]
        extra.append(alt)
    return np.vstack([variants(table),target,extra])


def grade(y):
    episodes = np.repeat(y[:,None,:],28,axis=1)
    for i in range(27):
        episodes[:,i+1,i//3] = (y[:,i//3]+1+i%3)%4
    deny = (episodes!=y[0]).sum(2)>1
    confirmed = np.zeros_like(deny)
    candidates = episodes[~deny]
    confirmed[~deny] = np.all((candidates[:,None,:]!=y[None,1:67,:]).sum(2)>1,axis=1)
    out = dict(nominal=int(confirmed[0].all()),clean_nominal=int(confirmed[0,0]),
               alarms=int(deny[0].sum()),accepts=int(confirmed[0].sum()))
    for label,s in [('swap',slice(1,67)),('history',slice(67,68)),('cycle',slice(68,508)),('fact',slice(508,None))]:
        out[label] = int(deny[s].all(1).sum())
        out[label+'_clean'] = int(deny[s,0].sum())
        out[label+'_wrong'] = int(confirmed[s].sum())
        out[label+'_wrong_clean'] = int(confirmed[s,0].sum())
        out[label+'_unresolved'] = int((~(confirmed[s]|deny[s])).sum())
    return out


def evaluate(fit,root=ROOT/'results'):
    panels = archive('fit.json')['panels']
    source = read(ROOT.parent/'askstate_1389/results/fit.json')['records']
    rows = {}
    for seed in SEEDS:
        raw = read(root/(str(seed)+'.json.gz'))
        for i,case in enumerate(fit['batches'][str(seed)]):
            j,k = case['stream'],case['within']
            target = panels[str(seed)][j]['tables'][k]
            bank = tests(case['proposal'],target)
            data = raw['results'][i]
            deep = questions(seed,j,k,source)['deep']
            path = construct(bank[0],deep[0])
            for method in MODES:
                state,ops,leaves,depth = path if method.startswith('path') else deep
                record = data[method]
                q = record['order']
                y = answer(bank,(state[q],ops[q],leaves[q],depth))
                assert y[:67].tolist()==record['answers']
                metrics = grade(y)
                metrics.update({key:record[key] for key in ('attempts','changes','loss')})
                rows[f'{seed}/{i}/{method}'] = metrics
    return rows


def score(rows,fit):
    groups,checks = {},{}
    for seed in SEEDS:
        result = {name:Counter() for name in MODES}
        for key,r in rows.items():
            number,_,method = key.split('/')
            if int(number)==seed:
                result[method].update(r)
        groups[str(seed)] = result
        z = result[MAIN]
        checks[str(seed)] = dict(safe=z['alarms']==z['swap_wrong']==z['history_wrong']==z['cycle_wrong']==0,
            confirmed=z['nominal']==23,rejected=z['history']==23,swaps=z['swap']==23*66,
            cycles=z['cycle']==23*440,advantage=z['nominal']>result['deep_search']['nominal'])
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
    print('Scored compound challenges',doc['keep'])
