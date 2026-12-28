"""Account separately for question count, repetitions, missed interventions and cost."""
from pathlib import Path
from itertools import combinations
import time
import sys
from train import read,save,digest,ROOT,SEEDS,MAIN,METHODS,teacher


def evaluate(fit,root=ROOT/'results'):
    rows={}
    for seed in map(str,SEEDS):
        data=read(root/(seed+'.json.gz'))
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
                        repeat=n-len({q for q,_,_ in r['log']}),cost=n+sum(q>=91 for q,_,_ in r['log']),
                        diff=sum(x!=y for x,y in zip(vals,session['exact']['now'])))
            out[name]=entries
        rows[seed]=out
    return rows


def score(rows,fit):
    groups={}
    checks={}
    for seed,run in rows.items():
        for batch,start in [('old',0),('new',16)]:
            for k in ('clean','swap'):
                prefix=f'{seed}/{batch}/{k}'
                for f in range(14):
                    key=prefix+'/'+str(f)
                    panel={}
                    for m in METHODS:
                        tests=[run[f'{j}/{k}/{f}'][m] for j in range(start,start+16)]
                        z={h:sum(s[h] for s in tests) for h in ('valid','correct','wrong','defer','asks','actual','diff','cost','repeat')}
                        panel[m]=dict(**z,lost=sum(bool(s['drops']) for s in tests))
                    groups[key]=panel
                    if f<13:
                        a=panel[MAIN]
                        checks[key]=not (a['wrong'] or a['lost'] or a['diff']) and 10*a['correct']>=9*a['valid']
                    if f==0:
                        checks[key+'/repeat']=panel[MAIN]['repeat']<panel['plain']['repeat']
                def low(m):
                    return min(groups[prefix+'/'+str(i)][m]['correct'] for i in range(13))
                checks[prefix+'/gain']=low(MAIN)>low('plain') and low(MAIN)>=low('unique')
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
