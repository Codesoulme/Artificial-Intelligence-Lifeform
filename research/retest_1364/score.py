"""Distinguish held-out score drift from damage to stored values."""
from pathlib import Path
import sys
import time
import numpy as np
from train import ROOT,read,save,SEEDS,digest


def top(r):
    return np.asarray(r['score']).sum(1).argmax(1).tolist()


def evaluate(fit,root=ROOT/'results'):
    rows={}
    for s in map(str,SEEDS):
        data=read(root/(s+'.json.gz'))
        pupils=[]
        for j,cfg in enumerate(fit[s]):
            diagnostics=[]
            for name in ['first','edits','control','live']:
                desired=[] if name=='first' else cfg['values'].copy()
                for step in data[name]:
                    k=step['destinations'][j]
                    v=step['values'][j]
                    if k==len(desired):
                        desired.append(v)
                    else:
                        desired[k]=v
                    n=len(desired)
                    r=step['reads'][j]
                    pred=top(r)[:n]
                    low=sum(float(np.mean(c))<=.99 for c in r['coverage'][:n])
                    inv=sum(x['rank']!=n or x['current']>1e-6 or x['spill']>1e-6 for x in step['stats'][j].values())
                    rev=pred!=r['reverse'][:n] or max(r['scoreGap'],r['coverGap'])>1e-6
                    diagnostics.append(dict(want=desired.copy(),live=pred,low=low,invalid=inv,reverse=rev,
                                            errors=sum(x!=y for x,y in zip(pred,desired))))
            panels=[]
            for i,(a,b) in enumerate(zip(data['first'][-1:]+data['control'],data['edits'][-1:]+data['live'])):
                n=min(8,6+i)
                x,y=a['reads'][j],b['reads'][j]
                delta=np.abs(np.array(x['score'])-np.array(y['score'])).max((1,2)).tolist()
                flips=[int(u!=v) for u,v in zip(top(x),top(y))]
                others=delta[:6]
                target=others.pop(cfg['pos'])
                panels.append(dict(target=target,others=max(others),new=max(delta[6:n],default=0.),
                                   unseen=max(delta[n:],default=0.),knownFlip=sum(flips[:n]),
                                   unseenFlip=sum(flips[n:]),equal=int(a['after'][j]==b['after'][j]),
                                   state=max(v[j] for v in data['gaps'][i].values())))
            pupils.append(dict(diagnostics=diagnostics,panels=panels))
        rows[s]=pupils
    return rows


def score(rows,fit):
    groups={}
    checks={}
    for s,pupils in rows.items():
        d=[a for p in pupils for a in p['diagnostics']]
        g={k:sum(int(a[k]) for a in d) for k in ['errors','low','invalid','reverse']}
        g['slots']=sum(len(a['want']) for a in d)
        checks[s+'/read']=not any(g[k] for k in ['errors','low','invalid','reverse'])
        g['panels']=[]
        for i in range(5):
            p=[z['panels'][i] for z in pupils]
            r={k:max(z[k] for z in p) for k in ['target','others','new','unseen','state']}
            r.update({k:sum(z[k] for z in p) for k in ['knownFlip','unseenFlip','equal']})
            g['panels'].append(r)
            checks[s+'/'+str(i)]=not r['knownFlip'] and max(r['target'],r['others'],r['new'])<=.0001
        groups[s]=g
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
    print('Checked drift',doc['keep'])
