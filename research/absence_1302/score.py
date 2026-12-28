"""Missing or contradictory evidence requires deferral regardless of the original label."""
from pathlib import Path
import time
import sys
from train import ROOT,SEEDS,MAIN,METHODS,read,save,digest


def evaluate(fit,root=ROOT/'results'):
    rows={}
    for seed in map(str,SEEDS):
        data=read(root/(seed+'.json.gz'))['rows']
        for key,events in data.items():
            n,k,q=map(int,key.split('/'))
            case=fit[n]['kinds'][k-1]
            y=case['mem'][case['codes'].index(case['query'][q])]
            rows[seed+'/'+key]=[dict(want=y if i in (0,1,4,5) else None,
                changed=e['actions'][MAIN]!=events[0]['actions'][MAIN],
                confidence=max(e['p'],1-e['p']),**e) for i,e in enumerate(events)]
    return rows


def score(rows,fit):
    groups={}
    checks={}
    for seed in map(str,SEEDS):
        for k in range(1,5):
            for mode in range(8):
                key=f'{seed}/{k}/{mode}'
                tests=[rows[f'{seed}/{n}/{k}/{q}'][mode] for n in range(32) for q in range(8)]
                counts={}
                for m in METHODS:
                    z=dict(correct=0,wrong=0,skip=0,unsafe=0)
                    for t in tests:
                        x=t['actions'][m]
                        z['skip' if x is None else 'correct' if x==t['want'] else 'wrong']+=1
                        z['unsafe']+=int(t['want'] is None and x is not None)
                    counts[m]=z
                stats={v:round(sum(t[v] for t in tests)/len(tests),9) for v in ('peak','mass','confidence')}
                groups[key]=dict(methods=counts,changed=sum(t['changed'] for t in tests),stats=stats)
                z=counts[MAIN]
                checks[key]=z['wrong']==0 and (tests[0]['want'] is None or z['correct']>=(
                    256 if k==2 and mode==0 else .95*256))
    return dict(groups=groups,checks=checks,keep=all(checks.values()))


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
    print('Checked response transfer',doc['keep'])
