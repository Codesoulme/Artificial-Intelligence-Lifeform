"""Replay each locked list and separate repair, abstention and damage."""
from pathlib import Path
import sys
import time
from train import (ROOT,read,save,digest,SEEDS,fingerprint,np,MAIN,CASES,ARMS,
                   fit_model,histories,probabilities,reports,rounded,rank,replay)


def evaluate(fit,root=ROOT/'results'):
    rows={}
    for seed in map(str,SEEDS):
        raw=read(root/(seed+'.json.gz'))
        model=raw['model']
        assert model==fit_model(int(seed)) and fingerprint(model)==raw['checksum']
        for u,k in zip(fit['seeds'],fit['widths']):
            z=raw['records'][str(k)]
            p=probabilities(histories(u,fit['count'])[0],model['theta'])
            assert fingerprint(dict(p=p.tolist()))==z['history']
            assert rank(p,k,model)==z['order']
            x,y,copy=reports(u,fit['count'],k)
            first=rounded(p[:,0])
            old=np.column_stack([np.where(first>=7500000,x[:,0],-1),first])
            methods={}
            for m,idx in z['order'].items():
                touched=np.zeros(len(x),bool)
                touched[idx]=True
                assert touched.sum()==len(idx)==int((first>=7500000).sum())//4
                assert (old[idx,0]>=0).all()
                changes={}
                for case in CASES:
                    updated=replay(old,idx,x[idx,1:],p,k,case,copy[idx])
                    assert np.array_equal(updated[~touched],old[~touched])
                    changes[case]=updated[idx].tolist()
                    updated[idx]=old[idx]
                    assert np.array_equal(updated,old)
                assert changes['echo']==changes['single']
                methods[m]=dict(idx=idx,changes=changes)
            rows[f'{seed}/{k}']=dict(old=old.tolist(),y=y.tolist(),methods=methods)
    return rows


def score(rows,fit):
    groups={}
    checks={}
    for key,rec in rows.items():
        before=np.asarray(rec['old'])[:,0]
        y=np.array(rec['y'])
        ok=before==y
        eligible=before>=0
        error=eligible&~ok
        n=int(eligible.sum())
        groups[key]=dict(n=n,old_wrong=int(error.sum()),baseline=int(error.sum())*4,tests={})
        for case in CASES:
            g=groups[key]['tests'][case]={}
            for m,arm in rec['methods'].items():
                idx=arm['idx']
                a=before.copy()
                a[idx]=np.array(arm['changes'][case])[:,0]
                right=a==y
                skip=(a<0)&eligible
                wrong=(a>=0)&~right
                repaired=int((error&right).sum())
                damaged=int((ok&wrong).sum())
                g[m]=dict(asked=len(idx),found=int(error[idx].sum()),repair=repaired,
                    damage=damaged,net=repaired-damaged,withdraw=int((error&skip).sum()),
                    lost=int((ok&skip).sum()),unchanged=int((eligible&(a==before)).sum()),
                    other=int((wrong&error&(a!=before)).sum()),cost=int(4*wrong.sum()+skip.sum()))
                if m==MAIN and case in ('independent','mixed'):
                    tag=key+'/'+case
                    checks[tag+'/cost']=g[m]['cost']<groups[key]['baseline']
                    checks[tag+'/harm']=5*damaged<=repaired
            if case in ('independent','mixed'):
                checks[tag+'/net']=g[MAIN]['net']>max(0,g['order']['net'],g['uncertain']['net'])
                checks[tag+'/reference']=10*g[MAIN]['net']>=9*g['analytic']['net']
        checks[key+'/echo']=all(arm['changes']['echo']==arm['changes']['single'] for arm in rec['methods'].values())
        checks[key+'/limit']=all(len(arm['idx'])==n//4 for arm in rec['methods'].values())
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
    print('Checked response transfer',doc['keep'])
