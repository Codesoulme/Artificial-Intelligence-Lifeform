"""Count wrong commitments, lost coverage and effects of sharing state."""
from pathlib import Path
import time
import sys
from train import read,save,digest,ROOT,SEEDS,MAIN,METHODS,CASES,items


def truth(w,t):
    p=t['visible'].copy()
    a,b,c,d=t['change']
    tab=dict(zip(t['codes'],t['values']))
    def current():
        return [tab.get(sum(1<<v for i,v in enumerate(p) if x>>i&1),-3) for x in items(w,3)]
    clean=current()
    p[a],p[b]=p[b],p[a]
    alt=current()
    p[c],p[d]=p[d],p[c]
    return dict(clean=clean,swap=alt,flip=alt,double=current())


def evaluate(fit,root=ROOT/'results'):
    rows={}
    for seed in map(str,SEEDS):
        data=read(root/(seed+'.json.gz'))['rows']
        for width,seq in fit.items():
            for j,t in enumerate(seq):
                rows[f'{seed}/{width}/{j}']=dict(gold=truth(int(width),t),events=data[width][j]['events'])
    return rows


def count(seq,case,m):
    tests=[(r['gold'][case],r['events'][m][case]) for r in seq]
    pairs=[(y,x) for want,z in tests for y,x in zip(want,z['now'])]
    bad=[y for y,x in pairs if x>=0 and y!=x]
    return dict(total=len(pairs),valid=sum(y>=0 for y,x in pairs),
                correct=sum(y==x for y,x in pairs),wrong=len(bad),
                defer=sum(x<0 for y,x in pairs),new=bad.count(-3),missing=bad.count(-1),
                conflict=bad.count(-2),old=sum(y>=0 for y in bad),
                asks=sum(len(z['log']) for want,z in tests),
                maxAsk=max(len(z['log']) for want,z in tests),
                empty=sum(not z['live'] for want,z in tests),
                many=sum(len(z['live'])>1 for want,z in tests),
                stalled=sum(len(z['live'])>1 and len(z['log'])<8 for want,z in tests))


def score(rows,fit):
    groups={}
    checks={}
    for seed in map(str,SEEDS):
        for width,seq in fit.items():
            prefix=f'{seed}/{width}'
            panel=[rows[prefix+'/'+str(j)] for j in range(len(seq))]
            opp=sum(a>=0 and b>=0 and a!=b for r in panel for a,b in zip(r['gold']['clean'],r['gold']['swap']))
            variants={k:{m:count(panel,k,m) for m in METHODS} for k in CASES}
            comp=[(r['gold'][CASES[j%2]],r['events'][MAIN][CASES[j%2]]) for j,r in enumerate(panel)]
            changed=sum(a!=b for _,z in comp for a,b in zip(z['now'],z['later']))
            shared=sum(a!=b for _,z in comp for a,b in zip(z['now'],z['shared']))
            wrong=sum(a!=b and b>=0 for gold,z in comp for a,b in zip(gold,z['shared']))
            diff=sum(r['events'][MAIN][k]!=r['events']['table'][k] for r in panel for k in CASES)
            groups[prefix]=dict(opposite=opp,changed=changed,shared=shared,wrong=wrong,diff=diff,variants=variants)
            for k in CASES[:2]:
                z=variants[k][MAIN]
                checks[prefix+'/'+k]=not z['wrong'] and z['maxAsk']<=8 and 10*z['correct']>=9*z['valid']
            def gain(method):
                return sum(variants[k][method]['correct'] for k in CASES[:2])
            checks[prefix+'/gain']=gain(MAIN)>max(gain('random'),gain('silent'))
            checks[prefix+'/recall']=changed==0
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
