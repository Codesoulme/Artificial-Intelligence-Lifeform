"""Accuracy, wrong binding, abstention, review costs and actual fault incidence."""
from collections import Counter
from pathlib import Path
import sys
import time

from train import ROOT,MAIN,SEEDS,MODES,KINDS,read,save,digest,read_archive,archived


def evaluate(fit,root=ROOT/'results'):
    rows = {}
    for seed in SEEDS:
        data = read(root/(str(seed)+'.json.gz'))
        raw = read_archive(str(seed)+'.json.gz')
        for j,stream in enumerate(fit['streams']):
            trials = stream['trials']+archived(seed,j,stream['source'],raw)
            for item,answers in zip(trials,data['results'][j],strict=True):
                expected,kind,turn,_,_ = item
                for method,(choice,log) in answers.items():
                    row = rows.setdefault(f'{seed}/{j}/{kind}/{method}',Counter())
                    row.update(total=1,correct=int(choice>=0 and choice==expected),
                               wrong=int(choice>=0 and choice!=expected),abstain=int(choice<0),
                               questions=len(log),triggered=int(kind in ('feedback','storage') or
                                                               (kind=='review' and turn<len(log))))
    return rows


def score(rows,fit):
    groups,checks = {},{}
    for seed in SEEDS:
        totals = {kind:{name:Counter() for name in MODES} for kind in KINDS}
        for key,counts in rows.items():
            number,_,kind,name = key.split('/')
            if number==str(seed):
                totals[kind][name].update(counts)
        groups[str(seed)] = totals
        z = {kind:v[MAIN] for kind,v in totals.items()}
        checks[str(seed)] = dict(safe=all(r['wrong']==0 for r in z.values()),
            clean=z['clean']['correct']>=.95*z['clean']['total'],
            faults=all(z[k]['correct']>=.8*z[k]['total'] for k in ('feedback','review','storage')),
            gain=all(z[k]['correct']>max(totals[k][m]['correct'] for m in ('random','silent'))
                     for k in ('feedback','storage')),
            archives=z['original']['correct']==6 and z['original']['abstain']==2 and z['edited']['correct']>=5)
    return dict(groups=groups,checks=checks,keep=all(all(r.values()) for r in checks.values()))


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
    print('Scored fault recovery',doc['keep'])
