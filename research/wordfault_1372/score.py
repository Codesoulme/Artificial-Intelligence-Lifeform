"""Measure false removals, omissions and systematic language errors."""
from pathlib import Path
import sys
import time
import numpy as np
from train import ROOT,read,save,SEEDS,digest,examples,METHODS,MAIN,WORDS,CONTROL,NEW


def evaluate(fit,root=ROOT/'results'):
    lookup={p.format(x,y):int((x,y)[i]==WORDS[1]) for p,i in CONTROL+NEW for x in WORDS for y in WORDS}
    out={}
    for s in map(str,SEEDS):
        d=read(root/(s+'.json.gz'))
        for name,args in fit['panels'].items():
            cases=[]
            for j,r in enumerate(examples(*args)):
                selected=d['panels'][name][j]
                bad=set(r['bad'])
                methods={}
                truth=[x if i in bad else r['now'][i] for i,x in enumerate(r['old'])]
                errors=misread=zeros=0
                for a,b,sender,text,value in selected['reports']:
                    errors+=int((value>0)!=(truth[a]==truth[b]))
                    zeros+=int(value==0)
                # Label the error of the reader separately from a false statement.
                misread=sum((v>0)!=lookup[text] for a,b,s,text,v in selected['reports'])
                for m in METHODS:
                    pick=set(selected[m]['undo'])
                    possible=selected[m]['possible']
                    methods[m]=dict(complete=int(pick==bad),wrong=len(pick-bad),missing=len(bad-pick),
                              rejected=int(not possible),ambiguous=int(possible>1),correct=len(pick&bad))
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
                cases.append(dict(methods=methods,errors=errors,misread=misread,zeros=zeros,faults=faults,checks=checks,final=final))
            out[s+'/'+name]=cases
    return out


def score(rows,fit):
    groups={}
    checks={}
    for key,cases in rows.items():
        data={m:{k:sum(r['methods'][m][k] for r in cases) for k in first}
              for m,first in cases[0]['methods'].items()}
        groups[key]=dict(methods=data,faults=sum(r['faults'] for r in cases),reads=sum(r['checks'] for r in cases))
        for k in ['errors','misread','zeros']:
            groups[key][k]=sum(r[k] for r in cases)
        a=data[MAIN]
        checks[key+'/safe']=not a['wrong'] and not a['rejected']
        if key.endswith('/live'):
            checks[key+'/live']=not groups[key]['faults'] and a['correct']>0
        else:
            checks[key+'/trusted']=a['complete']>=data['trusted']['complete'] and a['missing']<=data['trusted']['missing']
    for s in map(str,SEEDS):
        for p in ('six','eight','twelve'):
            prefix=s+'/'+p+'_'
            def sums(m,k,cond=('base','one','sender','novel','two')):
                return sum(groups[prefix+c]['methods'][m][k] for c in cond)
            checks[prefix+'gain']=sums(MAIN,'complete')>sums('trusted','complete') and sums(MAIN,'missing')<sums('trusted','missing')
            both=('sender','novel')
            checks[prefix+'matched']=sums(MAIN,'wrong',both)<sums('one','wrong',both) and sums(MAIN,'complete',both)>=max(sums(m,'complete',both) for m in ('sender','form'))
    ok=[y==int(v>0) for text,y,v in fit['probes']]
    checks['language']=all(ok[:12]) and sum(ok[12:])>=22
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
    print('Checked Chinese reports',doc['keep'])
