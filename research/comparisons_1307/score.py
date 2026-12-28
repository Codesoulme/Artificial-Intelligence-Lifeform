"""Evaluate attainment of the identifiable answers and both costs."""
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


def count(panel,k,m):
    tests=[(r['gold'][k],r['events'][m][k],r['events']['full'][k]['now']) for r in panel]
    pairs=[(y,x,ref) for want,z,limit in tests for y,x,ref in zip(want,z['now'],limit)]
    return dict(total=len(pairs),valid=sum(y>=0 for y,x,r in pairs),
                correct=sum(y==x for y,x,r in pairs),wrong=sum(x>=0 and y!=x for y,x,r in pairs),
                over=sum(x>=0 and x!=r for y,x,r in pairs),bits=sum(z['bits'] for y,z,u in tests),
                cost=sum(z['cost'] for y,z,u in tests),maxAsk=max(z['bits'] for y,z,u in tests),
                many=sum(len(z['live'])>1 for y,z,u in tests),
                empty=sum(not z['live'] for y,z,u in tests))


def score(rows,fit):
    groups={}
    checks={}
    for seed in map(str,SEEDS):
        for width,seq in fit.items():
            key=f'{seed}/{width}'
            panel=[rows[key+'/'+str(j)] for j in range(len(seq))]
            for k in CASES:
                name=key+'/'+k
                methods={m:count(panel,k,m) for m in METHODS}
                diff=sum(r['events'][MAIN][k]!=r['events']['table'][k] for r in panel)
                groups[name]=dict(variants=methods,diff=diff)
                if k in CASES[:2]:
                    a=methods[MAIN]
                    checks[name]=not (a['wrong'] or a['over']) and a['maxAsk']<=8 and 20*a['correct']>=19*methods['full']['correct']
                    if k=='clean':
                        checks[name+'/gain']=a['correct']>=methods['single']['correct']+int(int(width)>=12)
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
