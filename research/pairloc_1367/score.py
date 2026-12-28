"""Keep ambiguity, selection, abstention and observed state separate."""
from pathlib import Path
from collections import Counter
import sys
import time
import numpy as np
from train import ROOT,read,save,SEEDS,digest,examples,METHODS,MAIN


def controls(r):
    current=r['now']
    possible=[]
    for k in [None]+list(range(len(current))):
        v=current.copy()
        if k is not None:
            v[k]=r['old'][k]
        if all((v[a]==v[b])==y for a,b,y in r['obs']):
            possible.append(k)
    count=[0]*len(current)
    for a,b,y in r['obs']:
        if (current[a]==current[b])!=y:
            count[a]+=1
            count[b]+=1
    vote=count.index(max(count)) if max(count)>0 and count.count(max(count))==1 else None
    return possible,vote


def evaluate(fit,root=ROOT/'results'):
    out={}
    for s in map(str,SEEDS):
        d=read(root/(s+'.json.gz'))
        for name,args in fit['panels'].items():
            cases=[]
            for j,r in enumerate(examples(*args)):
                possible,vote=controls(r)
                selected={m:v[j]['choice'] for m,v in d['panels'][name].items()}
                selected.update(vote=vote,exact=possible[0] if len(possible)==1 else None)
                faults=0
                checks=0
                final=None
                if name=='live':
                    k=selected[MAIN]
                    desired=[]
                    for part in ['first','edits','again']:
                        if part=='again' and k is not None:
                            desired=r['old'].copy()
                        for i,step in enumerate(d[part]):
                            if part=='first':
                                desired.append(r['old'][i])
                            elif part=='edits' or (k is not None and k!=i):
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
                cases.append(dict(choices=selected,possible=possible,bad=r['bad'],faults=faults,checks=checks,final=final))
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
                bad=r['bad']
                pick=r['choices'][m]
                unique=len(r['possible'])==1 and r['possible'][0] is not None
                ambiguous=len(r['possible'])>1
                c.update(needed=int(unique),found=int(unique and pick==r['possible'][0]),empty=int(not bad),
                         ambiguous=int(ambiguous),uncertain=int(ambiguous and pick is not None),
                         none=int(not r['possible']),correct=int(pick in bad),
                         wrong=int(pick is not None and pick not in bad),stay=int(pick is None),
                         cleanEdit=int(not bad and pick is not None),disagree=int(pick!=r['choices']['exact']))
            g[m]=dict(c)
        groups[key]=dict(methods=g,faults=sum(r['faults'] for r in cases),reads=sum(r['checks'] for r in cases))
        a=g[MAIN]
        if key.endswith('/live'):
            checks[key]=not groups[key]['faults'] and a['correct']>0 and not a['disagree']
        elif not key.endswith('/double'):
            checks[key+'/safe']=not (a['wrong'] or a['uncertain'] or a['cleanEdit'])
            checks[key+'/find']=a['needed']>0 and a['found']*10>=a['needed']*9
            checks[key+'/controls']=a['correct']>max(g['hidden']['correct'],g['vote']['correct'])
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
    print('Checked localization',doc['keep'])
