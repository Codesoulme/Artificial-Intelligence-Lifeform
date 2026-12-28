"""Measure false removals, omissions and the contribution of network tie breaks."""
from pathlib import Path
import sys
import time
import numpy as np
from train import ROOT,read,save,SEEDS,digest,examples,METHODS,MAIN,stimuli


def evaluate(fit,root=ROOT/'results'):
    out={}
    for s in map(str,SEEDS):
        d=read(root/(s+'.json.gz'))
        for name,args in fit['panels'].items():
            cases=[]
            for j,r in enumerate(examples(*args)):
                selected=d['panels'][name][j]
                obs,_,_=stimuli(name,args,j,r)
                initial=set(selected['none']['undo'])
                methods={}
                bad=set(r['bad'])
                for m,result in selected.items():
                    pick=set(result['undo'])
                    direct=sum(b<0 for a,b,y in result['questions'])
                    pairs=[(a,b) for a,b,y in obs+result['questions']]
                    l=len(result['questions'])
                    possible=result['exact']+result['once']
                    methods[m]=dict(direct=direct,weighted=l+direct,repeat=len(pairs)-len(set(pairs)),
                             rejected=int(not possible),ambiguous=int(possible>1),asked=l,complete=int(pick==bad),
                             missing=len(bad-pick),wrong=len(pick-bad),gain=len((pick-initial)&bad),
                             differs=int(result['questions']!=selected['weight']['questions']))
                faults=0
                checks=0
                final=None
                if name=='live':
                    k=selected[MAIN]['undo']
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
                cases.append(dict(methods=methods,faults=faults,checks=checks,final=final))
            out[s+'/'+name]=cases
    return out


def score(rows,fit):
    groups={}
    checks={}
    for key,cases in rows.items():
        data={m:{k:sum(r['methods'][m][k] for r in cases) for k in first}
              for m,first in cases[0]['methods'].items()}
        groups[key]=dict(methods=data,faults=sum(r['faults'] for r in cases),reads=sum(r['checks'] for r in cases))
        a=data[MAIN]
        checks[key+'/safe']=not a['wrong']
        if key.endswith('/live'):
            checks[key+'/live']=not groups[key]['faults'] and a['gain']>0 and not a['rejected']
        elif not key.endswith('_double'):
            checks[key+'/available']=not a['rejected']
            checks[key+'/none']=a['complete']>data['none']['complete'] and a['missing']<data['none']['missing']
            checks[key+'/other']=a['complete']>=max(data[m]['complete'] for m in ['direct','network'])
    for seed in SEEDS:
        keys=[k for k in groups if k.startswith(str(seed)+'/') and not k.endswith(('/live','_double'))]
        def total(m,k,only_errors=False):
            return sum(groups[n]['methods'][m][k] for n in keys if not only_errors or not n.endswith('_clean'))
        checks[str(seed)+'/learn']=total(MAIN,'complete')>total('weight','complete') and total(MAIN,'missing')<total('weight','missing') and total(MAIN,'direct')<=total('weight','direct')
        checks[str(seed)+'/strict']=total(MAIN,'wrong',True)<total('strict','wrong',True)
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
    print('Checked answer errors',doc['keep'])
