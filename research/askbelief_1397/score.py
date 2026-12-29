"""Prefix scores with a random control given exactly the active question count."""
from collections import Counter
from pathlib import Path
import sys
import time
from train import ROOT,MAIN,MODES,POLICIES,SEEDS,read,save,digest,sample


def ready(row,i):
    return row['valid'][i] and row['confidence'][i]>=.995


def measure(pair,policy,i,limit,true):
    log = pair['active' if policy=='active' else 'random']
    controller = pair['active'] if policy=='matched' else log
    k = next((j for j in range(limit+1) if ready(controller[j],i)),limit)
    row = log[k]
    accept = int(ready(row,i))
    exact = int(row['table'][i]==true)
    original = int(log[0]['table'][i]==true)
    start = int(ready(log[0],i))
    return dict(asked=k,correct=exact*accept,wrong=(1-exact)*accept,pending=1-accept,
                early=(1-exact)*accept*int(k<limit),full=exact,new=exact*accept-original*start,
                old_correct=int(log[0]['valid'][i])*original,old_wrong=int(log[0]['valid'][i])*(1-original))


def evaluate(fit,root=ROOT/'results'):
    rows = {}
    for seed in SEEDS:
        raw = read(root/(str(seed)+'.json.gz'))['results']
        for b,panel in enumerate(raw):
            truth = sample(seed,b)[-1].tolist()
            for mode in MODES:
                for policy in POLICIES:
                    for limit in range(4):
                        for i,true in enumerate(truth):
                            rows[f'{seed}/{b}/{mode}/{policy}/{limit}/{i}'] = measure(panel[mode],policy,i,limit,true)
    return rows


def score(rows,fit):
    groups,checks = {},{}
    for seed in SEEDS:
        data = {}
        for key,r in rows.items():
            number,_,mode,policy,k,_ = key.split('/')
            if int(number)==seed:
                data.setdefault('/'.join((mode,policy,k)),Counter()).update(r)
        groups[str(seed)] = data
        z = data['learn/active/3']
        checks[str(seed)] = dict(sufficient=z['correct']>=112,safe=z['wrong']==0,budget=z['asked']<=320,
            advantage=all(z['correct']>data['learn/'+m+'/3']['correct'] for m in ('random','matched')),
            competitive=z['correct']>=data['fixed/active/3']['correct'])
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
    print('Scored transfer',doc['keep'])
