"""Partition error differences on jointly answered questions and selective replies."""
from pathlib import Path
from itertools import combinations
import sys
import time
from train import ROOT,read,save,digest,SEEDS,teacher,FAULTS,METHODS,MAIN

FIELDS='correct wrong skip valid cost asks used lost finalLost unique empty'.split()


def evaluate(fit,root=ROOT/'results'):
    out={}
    for seed in map(str,SEEDS):
        rows=read(root/(seed+'.json.gz'))
        for key,methods in rows.items():
            j,k,f=key.split('/')
            t=fit[int(j)]
            true=0
            if k=='clean':
                t=dict(t,change=[0,0])
            else:
                true=1+list(combinations(range(14),2)).index(tuple(sorted(t['change'][:2])))
            gold=teacher(t)[1]
            measures={}
            for m,r in methods.items():
                log=r['log']
                final=r['final'] if 'final' in r else log[-1][2] if log else list(range(92))
                lost=next((turn for turn,(_,_,ids) in enumerate(log,1) if true not in ids),0)
                ans=r['now']
                measures[m]=dict(correct=sum(x==y for x,y in zip(ans,gold)),wrong=sum(x>=0 and x!=y for x,y in zip(ans,gold)),
                    skip=ans.count(-4),valid=sum(y>=0 for y in gold),asks=len(log),
                    cost=sum(1+int(q>=91) for q,y,c in log),used=sum(p<=len(log) for p in FAULTS[f]),
                    lost=int(bool(lost)),firstDrop=lost,finalLost=int(true not in final),
                    unique=int(len(final)==1),empty=int(not final),remaining=len(final))
            split=[0]*4
            for a,b,y in zip(methods['plain']['now'],methods['weighted']['now'],gold):
                if a>=0 and a!=y:
                    split[0 if b<0 else 1]+=1
                if b>=0 and b!=y:
                    split[2 if a<0 else 3]+=1
            out[seed+'/'+key]=dict(measures=measures,split=split)
    return out


def score(rows,fit):
    groups={}
    checks={}
    for seed in map(str,SEEDS):
        for k in ('clean','swap'):
            for f in FAULTS:
                batch=[rows[f'{seed}/{j}/{k}/{f}'] for j in range(len(fit))]
                totals={m:{v:sum(r['measures'][m][v] for r in batch) for v in FIELDS} for m in METHODS}
                split=[sum(r['split'][i] for r in batch) for i in range(4)]
                key=f'{seed}/{k}/{f}'
                groups[key]=dict(totals=totals,split=split)
                if f!='three':
                    a=totals[MAIN]
                    checks[key+'/coverage']=10*a['correct']>=9*a['valid']
                    checks[key+'/safe']=not (a['wrong'] or a['lost'] or a['finalLost'])
                    checks[key+'/controls']=all(not totals[m]['wrong'] for m in ('hold','reopen','reserve','extra','long'))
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
