"""Test unseen bindings, selective deletion, reinstatement and conditional tree queries."""
from collections import Counter
from pathlib import Path
import sys
import time
import numpy as np
from train import ROOT,MAIN,MODES,SEEDS,read,save,digest,task,answer,worlds,target_rows,episodes


def respond(test,table):
    values,ops,leaves = test
    i,j = np.indices(values.shape[:2])
    pos = np.zeros_like(i)
    valid = np.ones_like(i,bool)
    for _ in range(7):
        a = table[i,ops[i,j,pos]]
        valid &= a<4
        pos = 2*pos+1+values[i,j,4+a%4]
    a = table[i,leaves[i,j,pos-127]]
    return np.where(valid&(a<4),values[i,j,a%4],4)


def evaluate(fit,root=ROOT/'results'):
    rows = {}
    for seed in SEEDS:
        raw = read(root/f'{seed}.json.gz')
        order = episodes(seed,fit)[0]
        targets = list(target_rows(seed,fit))
        for name in MODES:
            scores = np.asarray(raw['variants'][MAIN if name=='shift' else name]['scores'])
            if name=='shift':
                scores = np.roll(scores,1,axis=1)
            for t,(y,label) in enumerate(zip(scores,targets)):
                pred = np.where(y.max(2)>=fit['threshold'],y.argmax(2),4)
                live = label<4
                match = pred==label
                row = dict(ok=int((live&match).sum()),miss=int((live&(pred==4)).sum()),
                    extra=int((~match[:,:16]&~live[:,:16]).sum()),
                    fit=int((~match[:,16:]).sum()),exact=int(match.all(1).sum()))
                if t==3:
                    row['deleted'] = 64-row['extra']
                rows[f'{seed}/{name}/stage{t}'] = row
            for side in range(2):
                truth = worlds(25000000+seed+100*side,4)[0]%4
                layout = order[:,side*8:side*8+8]
                table = np.take_along_axis(pred,layout,1)
                direct = np.take_along_axis(targets[-1],layout,1)
                test = task(seed,side)
                gold = answer(test,truth)
                out = respond(test,table)
                right = out==gold
                rows[f'{seed}/{name}/tree{side}'] = dict(full=int((table==truth).all(1).sum()),
                    correct=int(right.sum()),pairs=int(right.reshape(16,2,32).all(1).sum()),
                    abstain=int((out==4).sum()),direct=int((answer(test,direct)==gold).sum()),
                    directfull=int((direct==truth).all(1).sum()))
    return rows


def score(rows,fit):
    groups,checks = {},{}
    for seed in SEEDS:
        summary = {k:Counter() for k in MODES}
        for key,row in rows.items():
            number,name,_ = key.split('/')
            if int(number)==seed:
                summary[name].update(row)
        groups[str(seed)] = summary
        z = summary[MAIN]
        checks[str(seed)] = dict(retain=z['ok']==1088,empty=z['extra']==z['fit']==0,
            recall=z['full']>=30 and z['correct']==z['direct'],
            benefit=z['ok']>max(summary[n]['ok'] for n in ('random','shift','plain')),
            depth=z['ok']>=summary['shallow']['ok'] and z['extra']+z['fit']<=summary['shallow']['extra']+summary['shallow']['fit'])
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
