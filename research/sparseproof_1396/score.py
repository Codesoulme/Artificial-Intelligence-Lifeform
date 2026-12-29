"""Use an exhaustive reference only after inference has completed."""
from collections import Counter
from itertools import permutations
from pathlib import Path
import sys
import time

import numpy as np
from train import ROOT,MAIN,MODES,SEEDS,LIMITS,read,save,digest,sample
from probe import exam,answer


def count(x,l,r,y):
    # For each fact map and each possible operator edge, count mismatching answers.
    maps = np.array(list(permutations(range(5))))
    costs = np.zeros((120,5,5),int)
    for j,a in zip(*np.where(y>=0)):
        left = x[j,a,maps[:,l[j,a]]]
        right = x[j,a,maps[:,r[j,a]]]
        values = np.where(x[j,a,5:],right[:,None],left[:,None])
        costs[:,a] += values!=y[j,a]
    distance = sum(costs[:,a,maps[:,a]] for a in range(5))
    return int(np.count_nonzero(distance<=1))


def assess(x,l,r,y,layout,true,pred,ref,options):
    j,i = np.where(y>=0)
    bit = x[j,i,layout[5+i]]
    fact = np.where(bit,r[j,i],l[j,i])
    miss = int((x[j,i,layout[fact]]!=y[j,i]).sum())
    accept = int(miss<=1 and len(set(layout))==10)
    unique = int(options==1)
    full = int(np.array_equal(layout,true))
    assert options and not (unique and accept and not full)
    return dict(seen=len(j),options=options,unique=unique,solved=unique*full,failed=unique*(1-full),
                guessed=(1-unique)*full,full=full,correct=accept*full,wrong=accept*(1-full),
                pending=1-accept,guard=accept*unique,answers=int((pred==ref).sum()),
                fact=int(all(layout[:5]==true[:5])),op=int(all(layout[5:]==true[5:])))


def evaluate(fit,root=ROOT/'results'):
    result = {}
    for seed in SEEDS:
        raw = read(root/(str(seed)+'.json.gz'))['results']
        for b in range(4):
            key,true,x,l,r,y = sample(seed,b)
            test = exam(key,5)
            gold = answer(true,test)
            for k in LIMITS:
                options = [count(x[i,:k],l[i,:k],r[i,:k],y[i,:k]) for i in range(16)]
                for mode in MODES:
                    row = raw[f'{b}/{k}'][mode]
                    table = np.array(row['table'])
                    values = answer(table,test)
                    assert values.tolist()==row['answers']
                    for i in range(16):
                        result[f'{seed}/{b}/{k}/{mode}/{i}'] = assess(x[i,:k],l[i,:k],r[i,:k],y[i,:k],
                            table[i],true[i],values[i],gold[i],options[i])
    return result


def score(rows,fit):
    groups,checks = {},{}
    for seed in SEEDS:
        data = {}
        for key,r in rows.items():
            number,_,k,mode,_ = key.split('/')
            if int(number)==seed:
                data.setdefault(k+'/'+mode,Counter()).update(r)
        groups[str(seed)] = data
        z = data['8/learn']
        checks[str(seed)] = dict(sufficient=z['unique']>=16,safe=z['wrong']==0,
            advantage=all(z['solved']>data['8/'+m]['solved'] for m in ('init','fixed','shuffle')),
            competitive=z['solved']>=data['8/adam']['solved'],
            transfer=all(z['answers']>data['8/'+m]['answers'] for m in ('init','fixed')))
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
