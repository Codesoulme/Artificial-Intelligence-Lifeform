"""Only this stage uses transfer decisions to compare the locked paths."""
from train import ROOT,MAIN,KEYS,TASKS,read,digest,save
from pathlib import Path
import sys
import time
import numpy as np

PARTS=('say','matched','new')


def evaluate(fit):
    data=read(ROOT/'transfer.json.gz')
    out={}
    for name,f in fit.items():
        key,task=name.split('/')
        votes=np.array([list(r['votes'][key]) for r in data],dtype=np.int8)
        gold=np.array([r[task] for r in data])
        loss=votes!=gold[:,None]
        best=int(loss.sum(0).argmin())
        modes={p+k:idx for p in ('active','equal','fixed') for k,idx in f[p]['states'].items()}
        modes.update(manual=f['manual'],full=f['full'],oracle=[best])
        decisions={}
        for mode,idx in modes.items():
            if idx:
                vals=votes[:,idx]
                sure=vals.min(1)==vals.max(1)
                pred=np.where(sure,vals[:,0],2)
            else:
                sure=np.zeros(len(data),bool)
                pred=np.full(len(data),2)
            decisions[mode]=dict(pred=pred.tolist(),unresolved=np.flatnonzero(~sure).tolist())
        out[name]=dict(modes=decisions,best=best,minimum={
            part:int(loss[[r['part']==part for r in data]].sum(0).min()) for part in PARTS})
    return out


def score(rows,fit):
    data=read(ROOT/'transfer.json.gz')
    groups={}
    for name,result in rows.items():
        key,task=name.split('/')
        groups[name]={}
        for mode,d in result['modes'].items():
            bad=[i for i,r in enumerate(data) if r[task]!=d['pred'][i]]
            parts={}
            for part in PARTS:
                idx=[i for i,r in enumerate(data) if r['part']==part]
                wrong=set(idx).intersection(bad)
                parts[part]=dict(correct=len(idx)-len(wrong),errors=len(wrong),
                    forced=sum(data[i][task]==2 for i in wrong),
                    refused=sum(d['pred'][i]==2 for i in wrong),
                    unresolved=len(set(idx).intersection(d['unresolved'])),
                    quartets=len(idx)//4-len({i//4 for i in wrong}))
            groups[name][mode]=dict(errors=len(bad),wrong=bad,parts=parts)
    checks={}
    for model in KEYS:
        cases=[groups[model+'/'+task] for task in TASKS]
        def total(mode):
            return sum(case[mode]['errors'] for case in cases)
        exact=all(p['errors']==p['unresolved']==0 for c in cases for p in c['active8']['parts'].values())
        checks[model]=exact and all(total('active8')<total(k) for k in ('active0','fixed8','equal8'))
    return dict(groups=groups,checks=checks,keep=all(checks[k] for k in MAIN))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    start=time.perf_counter_ns()
    model=read((Path(sys.argv[2]) if len(sys.argv)>1 else ROOT/'results')/'fit.json')
    rows=evaluate(model)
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
    print('Checked Mandarin transfer',doc['checks'],doc['keep'])
