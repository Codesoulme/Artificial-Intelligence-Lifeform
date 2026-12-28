"""Compute paired decisions, persistence of mistakes and expected regret."""
from pathlib import Path
import sys
import time
from train import (read,save,digest,ROOT,SEEDS,MAIN,CASES,tasks,fit_model,
                   rollout,predict,capture,fingerprint,np)


def references(x):
    high=np.full((2,x.shape[1]),.25)
    low=high.copy()
    rate=np.array([[0.],[.02]])
    curves={m:[] for m in ('counts','four','filter','mixture')}
    for i,obs in enumerate(x,1):
        a=np.where(obs>0,.8,.2)
        left=high*a
        right=low*(1-a)
        high=(1-rate)*left+rate*right
        low=rate*left+(1-rate)*right
        if i>=12:
            z=high+low
            curves['filter'].append(high[1]/z[1])
            curves['counts'].append(high[0]/z[0])
            curves['mixture'].append(high.sum(0)/z.sum(0))
            curves['four'].append(1/(1+4.**(-x[i-4:i].sum(0))))
    return {k:capture(.2+.75*np.array(v)) for k,v in curves.items()}


def evaluate(fit,root=ROOT/'results'):
    rows={}
    prefix,tails=tasks(fit)
    for seed in map(str,SEEDS):
        raw=read(root/(seed+'.json.gz'))
        models,trace=fit_model(int(seed))
        assert trace==raw['trace']
        for case,x in tails.items():
            methods=references(np.vstack([prefix,x]))
            for m,params in models.items():
                saved=raw['records'][m]
                state=saved['state']
                assert state['length']==12 and fingerprint(state)==saved['checksum']
                base=np.array(state['h'])
                assert np.array_equal(predict(params,prefix)[1],base)
                methods[m]=capture(rollout(params,x,base))
                assert saved['reads'][case]==methods[m]
            rows[f'{seed}/{case}']=methods
            for m,res in methods.items():
                for k in res:
                    assert res[k][0]==rows[f'{seed}/neutral'][m][k][0]
    return rows


def score(rows,fit):
    groups={}
    checks={}
    recovery={}
    totals={}
    for seed in map(str,SEEDS):
        durations={}
        costs={}
        runs={}
        for case in CASES:
            key=f'{seed}/{case}'
            for m,ans in rows[key].items():
                acts=np.array(ans['acts']).reshape(17,fit['count'],2)
                high,low=acts.transpose(2,0,1)
                if case=='reverse':
                    high,low=low,high
                right=(high==1)&(low==0)
                for i,(a,b) in enumerate(zip(high,low)):
                    charge=int((20-8*a+22*b).sum())
                    groups.setdefault(f'{key}/{i}',{})[m]=dict(high=int(a.sum()),low=int(b.sum()),
                         right=int(right[i].sum()),reverse=int(((a==0)&(b==1)).sum()),cost10=charge)
                    if i in (8,16):
                        costs[m]=costs.get(m,0)+charge
                if case=='reverse':
                    good=right[1:15]&right[2:16]&right[3:17]
                    start=np.where(good.any(0),1+good.argmax(0),0)
                    durations[m]=np.cumprod(~right[1:],axis=0).sum(0)
                    runs[m]=dict(hist=np.bincount(start,minlength=15).tolist(),
                         by8=int(((start>0)&(start<=8)).sum()),wrong=int(durations[m].sum()),
                         high_wrong=int(np.cumprod(1-high[1:],axis=0).sum()),
                         low_wrong=int(np.cumprod(low[1:],axis=0).sum()))
        for m,d in durations.items():
            delta=durations[MAIN]-d
            runs[m]['paired']=[int((delta<0).sum()),int((delta==0).sum()),int((delta>0).sum())]
        recovery[seed]=runs
        totals[seed]=costs
        for case,i,target in [('neutral',8,70),('continue',16,85),('reverse',8,70),('reverse',16,85)]:
            key=f'{seed}/{case}/{i}'
            checks[key]=100*groups[key][MAIN]['right']>=target*fit['count']
        checks[seed+'/by8']=100*runs[MAIN]['by8']>=70*fit['count']
        checks[seed+'/cost']=costs[MAIN]<min(costs['switch'],costs['steady'],120*fit['count'])
    return dict(groups=groups,checks=checks,totals=totals,recovery=recovery,keep=all(checks.values()))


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
