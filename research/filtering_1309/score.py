"""Measure inclusion, decision coverage and interventions that actually occurred."""
from pathlib import Path
from itertools import combinations
import time
import sys
from train import read,save,digest,ROOT,SEEDS,MAIN,METHODS,teacher


def evaluate(fit,root=ROOT/'results'):
    rows={}
    for seed in map(str,SEEDS):
        data=read(root/(seed+'.json.gz'))
        tests=[]
        for k,arr in enumerate(data['logits'],1):
            bad=[i for i,z in enumerate(arr) if (z>=0)!=(i.bit_count()<=1)]
            tests.append(dict(drop=[i for i in bad if i.bit_count()<=1],extra=[i for i in bad if i.bit_count()>1]))
        out={}
        for name,session in data['rows'].items():
            j,k,f=name.split('/')
            t=fit[int(j)]
            p=t['visible']
            truth=0
            if k=='clean':
                t=dict(t,change=[0,0])
            else:
                truth=1+list(combinations(range(14),2)).index(tuple(sorted(t['change'][:2])))
            gold=teacher(t)[1]
            entries={}
            for method,r in session.items():
                n=len(r['log'])
                dropped=[turn for turn,(_,_,kept) in enumerate(r['log'],1) if truth not in kept]
                vals=r['now']
                entries[method]=dict(valid=sum(y>=0 for y in gold),correct=sum(y==x for y,x in zip(gold,vals)),
                        wrong=sum(y!=x and x>=0 for y,x in zip(gold,vals)),defer=vals.count(-4),asks=n,
                        drops=dropped,actual=min(n,2) if f=='13' else int(0<int(f)<=n),
                        diff=sum(x!=y for x,y in zip(vals,session['one']['now'])))
            out[name]=entries
        rows[seed]=dict(tests=tests,out=out)
    return rows


def score(rows,fit):
    groups={}
    checks={}
    for seed,run in rows.items():
        checks[seed+'/rule']=all(not (a['drop'] or a['extra']) for a in run['tests'])
        for k in ('clean','swap'):
            for f in range(14):
                key=f'{seed}/{k}/{f}'
                panel={}
                for m in METHODS:
                    batch=[run['out'][f'{j}/{k}/{f}'][m] for j in range(len(fit))]
                    z={h:sum(s[h] for s in batch) for h in ('valid','correct','wrong','defer','asks','actual','diff')}
                    panel[m]=dict(**z,lost=sum(bool(s['drops']) for s in batch))
                groups[key]=panel
                if f<13:
                    a=panel[MAIN]
                    checks[key+'/match']=not (a['wrong'] or a['lost'] or a['diff'])
                    checks[key+'/cover']=all(10*panel[m]['correct']>=9*panel[m]['valid'] for m in (MAIN,'one'))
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
