"""Count initial queries separately and compare matched error opportunities."""
from collections import Counter
from pathlib import Path
import sys
import time
from train import ROOT,MAIN,SEEDS,MODES,KINDS,read,save,digest,schedule


def evaluate(fit,root=ROOT/'results'):
    rows = {}
    for seed in SEEDS:
        data = read(root/(str(seed)+'.json.gz'))
        for j,record in enumerate(data['output']):
            n = len(fit['panels'][str(seed)][j]['first'])
            for i,(k,kind,turn,delta) in enumerate(schedule(n)):
                paired = kind=='feedback' and turn<len(record['stop'][i][1])
                for name in MODES:
                    word,trace,size,choice,log = record[name][i]
                    assert len(trace)<=6 and len(log)<=3
                    fired = (kind=='storage' or (kind=='feedback' and turn<len(trace)) or
                             (kind=='review' and turn<len(log)))
                    counts = dict(total=1,correct=int(k==choice),wrong=int(choice>=0 and k!=choice),
                                  abstain=int(choice<0),asked=len(trace),extra=len(log),
                                  triggered=int(fired),ambiguous=int(size>1))
                    for family in ([kind,'paired'] if paired else [kind]):
                        rows.setdefault(f'{seed}/{j}/{family}/{name}',Counter()).update(counts)
    return rows


def score(rows,fit):
    groups,checks = {},{}
    for seed in SEEDS:
        z = {k:{m:Counter() for m in MODES} for k in (*KINDS,'paired')}
        for key,row in rows.items():
            number,j,family,method = key.split('/')
            if int(number)==seed:
                z[family][method].update(row)
        groups[str(seed)] = z
        correct = {m:sum(z[k][m]['correct'] for k in KINDS) for m in MODES}
        other = ('extend','random')
        checks[str(seed)] = dict(safe=all(z[k][MAIN]['wrong']==0 for k in KINDS),
            clean=z['clean'][MAIN]['correct']>=.95*z['clean'][MAIN]['total'],
            errors=all(z[k][MAIN]['correct']>=.9*z[k][MAIN]['total'] for k in KINDS[1:]),
            early=z['paired'][MAIN]['correct']>z['paired']['stop']['correct'],
            full=all(z['feedback'][MAIN]['correct']>z['feedback'][m]['correct'] for m in other),
            total=all(correct[MAIN]>=correct[m] for m in other))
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
    print('Scored tolerant questioning',doc['keep'])
