"""Report selective errors, abstention and inquiry costs using exact maps for evaluation only."""
from collections import Counter
from pathlib import Path
import sys
import time
from train import ROOT,MAIN,MODES,CASES,SEEDS,read,save,digest,sample


def evaluate(fit,root=ROOT/'results'):
    rows = {}
    for seed in SEEDS:
        raw = read(root/(str(seed)+'.json.gz'))['results']
        for b,panel in enumerate(raw):
            truth = sample(20000000+seed+100*b,False)[0].tolist()
            for case in CASES:
                log = panel[case]
                for mode in MODES:
                    for i,true in enumerate(truth):
                        for limit in range(4):
                            k = next((j for j in range(limit+1) if log[j]['accept'][mode][i]),limit)
                            accept = int(log[k]['accept'][mode][i])
                            full = int(log[k]['table'][i]==true)
                            rows[f'{seed}/{b}/{case}/{mode}/{limit}/{i}'] = dict(asked=k,
                                correct=accept*full,wrong=accept*(1-full),pending=1-accept,
                                missed=(1-accept)*full,early=int(k<limit)*(1-full),full=full,
                                queried=int(k>0))
    return rows


def score(rows,fit):
    groups,checks = {},{}
    for seed in SEEDS:
        data = {}
        for key,r in rows.items():
            number,_,case,mode,k,_ = key.split('/')
            if int(number)==seed:
                data.setdefault('/'.join((case,mode,k)),Counter()).update(r)
        groups[str(seed)] = data
        z = data['early/learn/3']
        local = data['early/local/3']
        checks[str(seed)] = dict(sufficient=z['correct']>=112,safe=z['wrong']==0,budget=z['asked']<=320,
            better=all(z['correct']>data['early/'+m+'/3']['correct'] for m in ('single','legacy')),
            beats_local=(z['wrong'],-z['correct'])<(local['wrong'],-local['correct']),
            shifted=data['late/learn/3']['wrong']==0)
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
