"""Count actions justified by every feasible assignment, and unresolved feedback."""
from pathlib import Path
from collections import Counter
import sys
import time
import numpy as np
from train import ROOT,read,save,SEEDS,digest,panel,METHODS,MAIN


def evaluate(fit,root=ROOT/'results'):
    out={}
    for s in map(str,SEEDS):
        d=read(root/(s+'.json.gz'))
        for name,args in fit['panels'].items():
            n=args[1]
            bits=((np.arange(2**n)[:,None]>>np.arange(n))&1).astype(bool)
            cases=[]
            for j,r in enumerate(panel(name,args)):
                selected=d['panels'][name][j]
                values=np.where(bits,np.array(r['old']),np.array(r['now']))
                ok=np.ones(len(bits),bool)
                for a,b,y in r['obs']:
                    ok&=(values[:,a]==values[:,b])==y
                assert ok.any()
                required=np.flatnonzero(bits[ok].all(0)).tolist()
                conflicts={}
                for m,v in selected.items():
                    state=values[sum(1<<k for k in v)]
                    conflicts[m]=sum(int((state[a]==state[b])!=y) for a,b,y in r['obs'])
                faults=0
                checks=0
                final=None
                if name=='live':
                    k=selected[MAIN]
                    desired=[]
                    for part in ['first','edits','again']:
                        if part=='again' and k:
                            desired=r['old'].copy()
                        for i,step in enumerate(d[part]):
                            if part=='first':
                                desired.append(r['old'][i])
                            elif part=='edits' or (k and i not in k):
                                desired[i]=r['now'][i]
                            n=len(desired)
                            z=step['reads'][j]
                            pred=np.array(z['score'])[:n].sum(1).argmax(1).tolist()
                            faults+=sum(x!=y for x,y in zip(pred,desired))
                            faults+=int(pred!=z['reverse'][:n] or max(z['scoreGap'],z['coverGap'])>1e-6)
                            faults+=sum(float(np.mean(x))<=.99 for x in z['coverage'][:n])
                            stats=step['stats'][j] or {}
                            faults+=sum(t['rank']!=n or max(t['current'],t['spill'])>1e-6 for t in stats.values())
                            checks+=n
                    final=pred
                cases.append(dict(choices=selected,required=required,bad=r['bad'],faults=faults,checks=checks,
                                  final=final,possible=int(ok.sum()),conflicts=conflicts))
            out[s+'/'+name]=cases
    return out


def score(rows,fit):
    groups={}
    checks={}
    for key,cases in rows.items():
        g={}
        for m in METHODS:
            c=Counter()
            for r in cases:
                targets=set(r['bad'])
                pick=set(r['choices'][m])
                forced=set(r['required'])
                c.update(needed=len(forced),edits=len(pick),hit=len(forced&pick),wrong=len(pick-targets),
                         unsupported=len(pick-forced),missing=len(targets-pick),multi=int(len(pick)>1),
                         mismatch=int(pick!=forced),complete=int(pick==targets),conflict=int(r['conflicts'][m]>0),
                         disagree=int(pick!=set(r['choices']['direct'])),errors=len(targets))
            g[m]=dict(c)
        groups[key]=dict(methods=g,faults=sum(r['faults'] for r in cases),reads=sum(r['checks'] for r in cases))
        a=g[MAIN]
        if key.endswith('/live'):
            checks[key]=not groups[key]['faults'] and a['multi']>0 and not a['mismatch']
        elif key.endswith('/regression'):
            old=[r for r in cases if set(r['choices']['legacy'])-set(r['bad'])]
            checks[key]=len(old)==12 and not any(set(r['choices'][MAIN])-set(r['bad']) for r in old)
        else:
            checks[key]=not (a['wrong'] or a['unsupported'] or a['mismatch'] or a['disagree'])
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
    print('Checked multiple reversals',doc['keep'])
