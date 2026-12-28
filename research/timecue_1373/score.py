"""Distinguish reading errors, inaccurate claims and state changes."""
from pathlib import Path
from collections import Counter
import sys
import time
import numpy as np
from train import ROOT,read,save,SEEDS,digest,examples,METHODS,MAIN,READERS,split


def evaluate(fit,root=ROOT/'results'):
    out={}
    for seed in map(str,SEEDS):
        d=read(root/(seed+'.json.gz'))
        for name,args in fit['panels'].items():
            cases=[]
            for j,r in enumerate(examples(*args)):
                selected=d['panels'][name][j]
                bad=set(r['bad'])
                actual={(a,b):y for a,b,y in r['obs']}
                methods={}
                for m in METHODS:
                    pick=set(selected[m]['undo'])
                    possible=selected[m]['possible']
                    mistakes=errors=0
                    if m in READERS:
                        for (a,b,s,text),vote in zip(selected['reports'],selected['votes'],strict=True):
                            truth=actual[a,b]
                            stated=truth^int((name=='live' or name.endswith('_false')) and s==0)
                            mistakes+=int(vote[m]!=stated)
                            errors+=int(vote[m]!=truth)
                    methods[m]=dict(complete=int(pick==bad),wrong=len(pick-bad),missing=len(bad-pick),
                           rejected=int(not possible),ambiguous=int(possible>1),correct=len(pick&bad),
                           misread=mistakes,errors=errors)
                faults=checks=0
                final={}
                change=int(selected['before']['undo']!=selected[MAIN]['undo'])
                for arm in ('before',MAIN) if name=='live' else ():
                    trace=dict(d,**d['branches'][arm])
                    k=selected[arm]['undo']
                    desired=[]
                    for part in ['first','edits','again']:
                        if part=='again' and k:
                            desired=r['old'].copy()
                        for i,step in enumerate(trace[part]):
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
                    final[arm]=pred
                cases.append(dict(methods=methods,faults=faults,checks=checks,final=final,change=change))
            out[seed+'/'+name]=cases
    return out


def score(rows,fit):
    groups={}
    checks={}
    for key,cases in rows.items():
        methods={m:{k:sum(r['methods'][m][k] for r in cases) for k in cases[0]['methods'][m]} for m in METHODS}
        groups[key]=dict(methods=methods,faults=sum(r['faults'] for r in cases),change=sum(r['change'] for r in cases),
                         reads=sum(r['checks'] for r in cases))
    for seed in map(str,SEEDS):
        live=groups[seed+'/live']
        a,b=[live['methods'][m] for m in (MAIN,'before')]
        checks[seed+'/live']=bool(not live['faults'] and live['change'] and b['misread'] and
                                 not a['wrong'] and a['missing']<b['missing'])
        for family in ['near','far','trap']:
            for c in ['clean','false']:
                label=family+'_'+c
                def merged(m):
                    return sum((Counter(groups[f'{seed}/{n}_{label}']['methods'][m]) for n in [6,8,12]),Counter())
                x=merged(MAIN)
                checks[seed+'/'+label]=not (x['wrong'] or x['rejected']) and all(
                    x['complete']>=merged(m)['complete'] and x['missing']<=merged(m)['missing'] for m in ['before','refit'])
                if label=='near_false':
                    checks[seed+'/benefit']=x['complete']>merged('before')['complete'] and x['missing']<merged('before')['missing']
    language={}
    totals=Counter()
    for family,samples in fit['probes'].items():
        count={m:sum(r['votes'][m]==r['truth'] for r in samples) for m in READERS}
        language[family]=count
        if family in ('train','old'):
            checks[family+'/retain']=all(r['votes'][MAIN]==r['truth'] for r in samples if
                  r['votes']['frozen']==r['truth'] or r['votes']['before']==r['truth'])
            if family=='old':
                fixes=[r for r in samples if r['votes']['frozen']!=r['truth']]
                checks['fixes']=len(fixes)==2 and all(r['votes'][MAIN]==r['truth'] for r in fixes)
        else:
            totals.update(count)
            checks[family+'/reading']=count[MAIN]>=max(30,count['refit'],count['before'])
    checks['transfer']=totals[MAIN]>max(totals[m] for m in ['refit','before','opposite'])
    return dict(groups=groups,language=language,checks=checks,keep=all(checks.values()))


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
    print('Checked correction transfer',doc['keep'])
