"""Score the retained edit separately from the revoked edit."""
from pathlib import Path
from collections import Counter
import sys
import time
import numpy as np
from train import ROOT,read,save,SEEDS,digest,ARMS,MAIN


def measure(step,j,truth,person,reference):
    n=len(truth)
    r=step['reads'][j]
    x=np.asarray(r['score'])
    y=np.asarray(reference['reads'][j]['score'])
    diff=abs(x-y)
    pred=x.sum(1).argmax(1)
    a,b,_=person['pos']
    errors=(pred[:n]!=truth).tolist()
    stats=step['stats'][j] if 'stats' in step else {}
    faults=sum(t['rank']!=n or t['current']>1e-6 or t['spill']>1e-6 for t in stats.values())
    faults+=sum(float(np.mean(c))<=.99 for c in r['coverage'][:n])
    faults+=int(pred[:n].tolist()!=r['reverse'][:n] or max(r['scoreGap'],r['coverGap'])>1e-6)
    return dict(faults=faults,errors=sum(errors),a=int(a<n and errors[a]),b=int(b<n and errors[b]),
                old=int(b<n and pred[b]==person['first'][b]),slots=n,
                known=float(diff[:n].max()),unseen=float(diff[n:].max(initial=0)),
                flips=int((pred[n:]!=y.sum(1).argmax(1)[n:]).sum()),
                equal=int(step['after'][j]==reference['after'][j]))


def evaluate(fit,root=ROOT/'results'):
    rows={}
    for s in map(str,SEEDS):
        data=read(root/(s+'.json.gz'))
        people=[]
        for j,p in enumerate(fit[s]):
            a,b,c=p['pos']
            first=p['first'][:]
            before=[measure(step,j,first[:i+1],p,step) for i,step in enumerate(data['first'])]
            for k,label,num in [(a,'a',0),(b,'b',1)]:
                first[k]=p['new'][num]
                before.append(measure(data[label],j,first,p,data[label]))
            first[a]=p['first'][a]
            cases={m:[] for m in ('ref',)+ARMS}
            for i,ref in enumerate(data['ref']):
                if i in [1,2]:
                    first.append(p['extra'][i-1])
                if i==3:
                    first[c]=p['new'][2]
                for m in cases:
                    step=ref if m=='ref' else data['trials'][m]['steps'][i]
                    cases[m].append(measure(step,j,first,p,ref))
            people.append(dict(before=before,cases=cases))
        rows[s]=people
    return rows


def score(rows,fit):
    groups={}
    checks={}
    for s,people in rows.items():
        def combine(v):
            return {k:(max if k in ('known','unseen') else sum)(x[k] for x in v) for k in v[0]}
        pre=combine([e for p in people for e in p['before']])
        g={m:combine([e for p in people for e in p['cases'][m]]) for m in ('ref',)+ARMS}
        groups[s]=dict(pre=pre,methods=g)
        checks[s+'/pre']=pre['errors']+pre['faults']+g['ref']['errors']+g['ref']['faults']==0
        checks[s+'/full']=g['full']['equal']==32 and g['full']['errors']==g['full']['faults']==0
        checks[s+'/replay']=g[MAIN]['errors']==g[MAIN]['faults']==0 and g[MAIN]['known']<=1e-5
        checks[s+'/retention']=g[MAIN]['b']<g['restore']['b']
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
    print('Checked selective updates',doc['keep'])
