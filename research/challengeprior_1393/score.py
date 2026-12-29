"""Count every single-answer substitution and separate swaps from historical mistakes."""
from collections import Counter
from pathlib import Path
import sys
import time

import numpy as np
from train import ROOT,MAIN,SEEDS,MODES,BUDGETS,archive,read,save,digest
from probe import answer,questions


def counts(hypotheses,truth):
    # First row is unedited. Each other row substitutes one of the three other values.
    n = len(truth)
    column = np.repeat(np.arange(n),3)
    alternate = (truth[column]+np.tile([1,2,3],n))%4
    base = (hypotheses!=truth).sum(1)
    distances = np.vstack([base,base+(hypotheses[:,column].T!=alternate[:,None]).astype(int)
                          -(hypotheses[:,column].T!=truth[column,None])])
    reject = distances[:,0]>1
    accept = ~reject & np.all(distances[:,1:]>1,axis=1)
    return int(accept.sum()),int(reject.sum()),int(accept[0]),int(reject[0])


def grade(predictions,actual,steps):
    p = predictions[:,steps]
    n = len(steps)
    trials = 1+3*n
    a,b,c,_ = counts(p,p[0])
    f,r,_,d = counts(p,actual[steps])
    distances = (p[1:]!=p[0]).sum(1)
    # A true swap never allows confirmation because its own mismatch count is at most one.
    # For distance two only the two changes back to the proposal prevent rejection.
    # For distance one only the 3*(n-1) changes in agreeing positions force rejection.
    swap_cases = np.where(distances>=3,trials,np.where(distances==2,trials-2,
                          np.where(distances==1,3*(n-1),0)))
    return dict(asked=n,nominal=int(a==trials),clean_nominal=c,swaps=int(sum(distances>=3)),
                clean_swaps=int(sum(distances>=2)),historical=int(r==trials),clean_history=d,
                false_alarms=b,false_accepts=f,wrong_cases=r,nominal_cases=a,
                swap_cases=int(swap_cases.sum()),trials=trials)


def evaluate(fit,root=ROOT/'results'):
    panels = archive('fit.json')['panels']
    source = read(ROOT.parent/'askstate_1389/results/fit.json')['records']
    rows = {}
    for seed in SEEDS:
        raw = read(root/(str(seed)+'.json.gz'))
        for i,case in enumerate(fit['batches'][str(seed)]):
            j,k = case['stream'],case['within']
            target = np.array(panels[str(seed)][j]['tables'][k])
            delta = int(np.sum(target!=case['proposal']))
            data = raw['results'][i]
            tasks = questions(seed,j,k,source)
            truth = {kind:answer(target[None,:],task)[0] for kind,task in tasks.items()}
            for method in MODES:
                kind = 'flat' if method=='flat' else 'deep'
                preds = np.array(data['answers'][kind])
                for budget in BUDGETS:
                    metrics = grade(preds,truth[kind],data['order'][method][:budget])
                    metrics['two'] = int(delta==2)
                    metrics['two_rejected'] = metrics['two']*metrics['historical']
                    rows[f'{seed}/{i}/{method}/{budget}'] = metrics
    return rows


def score(rows,fit):
    groups,checks = {},{}
    for seed in SEEDS:
        result = {f'{name}/{b}':Counter() for name in MODES for b in BUDGETS}
        for key,r in rows.items():
            number,_,method,budget = key.split('/')
            if int(number)==seed:
                result[method+'/'+budget].update(r)
        groups[str(seed)] = result
        z = result[MAIN+'/9']
        checks[str(seed)] = dict(safe=z['false_alarms']==z['false_accepts']==0,confirmed=z['nominal']>=21,
                                 rejected=z['historical']>=21,swaps=z['swaps']>=.95*23*66,
                                 advantage=all(z[k]>result[m+'/9'][k] for k in ('nominal','swaps') for m in ('flat','random')))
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
