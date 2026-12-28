"""Measure all swap trajectories against the unedited branch."""
from pathlib import Path
import sys
import time
import numpy as np
from train import ROOT,read,save,SEEDS,digest,GROUPS


def evaluate(fit,root=ROOT/'results'):
    rows={}
    for seed in map(str,SEEDS):
        data=read(root/(seed+'.json.gz'))
        baseline=data['trials']['all']
        results={}
        for name,steps in data['trials'].items():
            saved=sum(n for k,n in data['sizes'].items() if k.split('.')[1] in fit['swaps'][name])
            panels=[]
            for i,(step,control) in enumerate(zip(steps,baseline,strict=True)):
                n=min(8,6+i)
                cases=[]
                for j,lesson in enumerate(fit['lessons'][seed]):
                    v=lesson['values'][:]
                    for k,x in [(6,3),(7,2),(6,0),(7,1)][:i]:
                        if k==len(v):
                            v.append(x)
                        else:
                            v[k]=x
                    r=step['reads'][j]
                    ref=control['reads'][j]
                    score=np.array(r['score'])
                    base=np.array(ref['score'])
                    delta=abs(score-base)
                    pred=score.sum(1).argmax(1).tolist()
                    flips=pred!=base.sum(1).argmax(1)
                    constraints=step['stats'][j] if i else {}
                    faults=sum(x!=y for x,y in zip(pred[:n],v,strict=True))
                    faults+=int(pred[:n]!=r['reverse'][:n] or max(r['coverGap'],r['scoreGap'])>1e-6)
                    faults+=sum(float(np.mean(c))<=.99 for c in r['coverage'][:n])
                    faults+=sum(x['rank']!=n or x['current']>1e-6 or x['spill']>1e-6 for x in constraints.values())
                    cases.append(dict(faults=faults,known=float(delta[:n].max()),unseen=float(delta[n:].max(initial=0)),
                                      flips=int(flips[:n].sum()),other=int(flips[n:].sum()),
                                      equal=int(step['after'][j]==control['after'][j])))
                panels.append(cases)
            results[name]=dict(saved=saved,panels=panels)
        rows[seed]=results
    return rows


def score(rows,fit):
    groups={}
    checks={}
    for s,results in rows.items():
        g={}
        for name,v in results.items():
            phases=[]
            for cases in v['panels']:
                p={k:sum(x[k] for x in cases) for k in ('faults','flips','other','equal')}
                p.update({k:max(x[k] for x in cases) for k in ('known','unseen')})
                phases.append(p)
            peak=max(p['known'] for p in phases)
            g[name]=dict(phases=phases,peak=peak,enough=peak<=.0001,saved=v['saved'])
        groups[s]=g
        checks[s+'/read']=all(not p['faults'] and not p['flips'] for z in g.values() for p in z['phases'])
    main=[k for k in GROUPS if max(g[k]['peak'] for g in groups.values())<=1e-5
          and max(g['except'+k]['peak'] for g in groups.values())>1e-4]
    checks['unique']=len(main)==1
    return dict(groups=groups,checks=checks,main=main,keep=all(checks.values()))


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
    print('Checked swaps',doc['keep'])
