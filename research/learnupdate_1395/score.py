"""Separate full recovery, selective acceptance, answer accuracy and context replay."""
from collections import Counter
from pathlib import Path
import sys
import time

import numpy as np
from train import ROOT,MAIN,SEEDS,MODES,SIZES,read,save,digest,worlds
from probe import exam,answer


def assess(table,correct,x,l,r,obs):
    n = len(table)//2
    j,i = np.indices(l.shape)
    values = x[:,:,table]
    branch = values[j,i,n+i]
    miss = int((values[j,i,np.where(branch,r,l)]!=obs).sum())
    accept = int(len(set(table))==2*n and miss<=1)
    full = int(np.array_equal(table,correct))
    return dict(full=full,fact=int(all(table[:n]==correct[:n])),op=int(all(table[n:]==correct[n:])),
                approved=accept*full,wrong=accept*(1-full),pending=1-accept,miss=miss)


def evaluate(fit,root=ROOT/'results'):
    result = {}
    for seed in SEEDS:
        raw = read(root/(str(seed)+'.json.gz'))['results']
        for n in SIZES:
            key = 13951000+seed+n
            true,x,l,r,y,changed = worlds(key,n)
            tests = exam(key,n)
            gold = answer(true,tests)
            for k in (12,24):
                for fault,obs in enumerate((y,changed)):
                    for mode in MODES:
                        row = raw[f'{n}/{k}/{fault}'][mode]
                        table = np.array(row['table'])
                        values = np.array(row['answers'])
                        assert np.array_equal(values,answer(table,tests))
                        assert np.array_equal(values[::2],row['before'])
                        for i in range(16):
                            counts = assess(table[i],true[i],x[i,:k],l[i,:k],r[i,:k],obs[i,:k])
                            counts['answers'] = int((values[i]==gold[i]).sum())
                            counts['pairs'] = int(((values[i]==gold[i]).reshape(2,32).all(0)).sum())
                            if i%2==0:
                                old = np.asarray(row['after'][i//2])
                                counts.update(retained=int(np.array_equal(old,values[i])),
                                    returned=int(sum(old==gold[i])),overwrite=int(sum(row['overwrite'][i//2]==gold[i])))
                            result[f'{seed}/{n}/{k}/{fault}/{mode}/{i}'] = counts
    return result


def score(rows,fit):
    groups,checks = {},{}
    for seed in SEEDS:
        totals = {}
        for key,r in rows.items():
            number,n,k,fault,mode,_ = key.split('/')
            if int(number)==seed:
                for width in (n,'all'):
                    totals.setdefault('/'.join([width,k,fault,mode]),Counter()).update(r)
        groups[str(seed)] = totals
        z = totals['all/12/1/learn']
        checks[str(seed)] = dict(recovery=z['full']>=28,correct=z['approved']>=28,safe=z['wrong']==0,
            retained=z['retained']==16,advantage=all(z['full']>totals['all/12/1/'+m]['full'] for m in ('init','fixed','shuffle')),
            competitive=z['full']>=totals['all/12/1/adam']['full'])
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
