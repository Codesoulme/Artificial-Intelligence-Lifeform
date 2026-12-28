"""Separate unavoidable ambiguity, remaining conflicts and direct verification costs."""
from pathlib import Path
from collections import Counter
import sys
import time
import numpy as np
from train import ROOT,read,save,SEEDS,digest,examples,METHODS,MAIN


def evaluate(fit,root=ROOT/'results'):
    out={}
    for s in map(str,SEEDS):
        d=read(root/(s+'.json.gz'))
        for name,args in fit['panels'].items():
            n=args[1]
            bits=((np.arange(2**n)[:,None]>>np.arange(n))&1).astype(bool)
            cases=[]
            for j,r in enumerate(examples(*args)):
                selected=d['panels'][name][j]
                values=np.where(bits,np.array(r['old']),np.array(r['now']))
                initial=set(selected['none']['undo'])
                methods={}
                def violates(v,obs):
                    return int(any((v[a]==(v[b] if b>=0 else r['now'][a]))!=y for a,b,y in obs))
                baseline=values[sum(1<<i for i in initial)]
                problem=violates(baseline,r['obs'])
                start=values
                for a,b,y in r['obs']:
                    start=start[(start[:,a]==start[:,b])==y]
                for m,result in selected.items():
                    keep=start
                    empty=0
                    for a,b,y in result['questions']:
                        before=len(keep)
                        keep=keep[(keep[:,a]==(keep[:,b] if b>=0 else r['now'][a]))==y]
                        empty+=int(len(keep)==before)
                    pick=set(result['undo'])
                    bad=set(r['bad'])
                    v=values[sum(1<<i for i in pick)]
                    direct=sum(b<0 for a,b,y in result['questions'])
                    methods[m]=dict(direct=direct,weighted=len(result['questions'])+direct,
                             ambiguous=int(len(keep)>1),unresolved=n-len(pick)-len(result['hold']),
                             asked=len(result['questions']),empty=empty,complete=int(pick==bad),
                             missing=len(bad-pick),wrong=len(pick-bad),gain=len((pick-initial)&bad),
                             conflict=violates(v,r['obs']+result['questions']),prior=violates(v,r['obs']),
                             added=violates(v,result['questions']),possible=len(keep))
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
                cases.append(dict(methods=methods,initial=problem,faults=faults,checks=checks,final=final))
            out[s+'/'+name]=cases
    return out


def score(rows,fit):
    groups={}
    checks={}
    for key,cases in rows.items():
        data={m:{k:sum(r['methods'][m][k] for r in cases) for k in first}
              for m,first in cases[0]['methods'].items()}
        groups[key]=dict(methods=data,faults=sum(r['faults'] for r in cases),reads=sum(r['checks'] for r in cases))
        if MAIN not in data:
            continue
        a=data[MAIN]
        checks[key+'/wrong']=not a['wrong']
        if key.endswith('/live'):
            checks[key+'/live']=not groups[key]['faults'] and min(a['gain'],a['direct'])>0
        else:
            b=data['pair']
            checks[key+'/pair']=a['complete']>b['complete'] and a['missing']<b['missing'] and a['conflict']<=b['conflict']
            checks[key+'/cost']=a['direct']<data['single']['direct']
            checks[key+'/single']=a['complete']>=max(data[m]['complete'] for m in ['single','random'])
            checks[key+'/balance']=a['complete']*100>=95*data['balance']['complete']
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
    print('Checked verification cost',doc['keep'])
