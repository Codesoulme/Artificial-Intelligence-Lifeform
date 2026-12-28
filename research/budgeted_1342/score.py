"""Verify only selected reports and replay actions with withdrawn values masked."""
from pathlib import Path
import sys
import time
from train import (ROOT,read,save,digest,SEEDS,fingerprint,np,MAIN,CASES,ARMS,
                   tasks,learn,advance,reliability,estimate,priority,verify,BUDGETS)


def evaluate(fit,root=ROOT/'results'):
    history,y,cases=tasks(fit)
    rows={}
    for seed in map(str,SEEDS):
        raw=read(root/(seed+'.json.gz'))
        theta=learn(int(seed))
        _,state=advance(history,theta)
        assert theta==raw['theta'] and state==raw['state'] and fingerprint(state)==raw['checksum']
        p=reliability(theta,raw['state'])
        for case,(x,edge,sample) in cases.items():
            z=raw['records'][case]
            same=x[:,0]==x[:,1]
            assert z['rate']==estimate(theta,sample)
            assert z['orders']==priority(p,same,z['rate'])
            for budget in BUDGETS:
                limit=int(same.sum())*budget//4
                rec={}
                for m,order in z['orders'].items():
                    ask=order[:limit]
                    assert len(ask)==limit and same[ask].all()
                    answers=edge[ask]
                    acts=verify(x,p,same,ask,answers)
                    rec[m]=dict(asked=ask,replies=answers.astype(int).tolist(),acts=acts.tolist())
                rows[f'{seed}/{case}/{budget}']=rec
    return rows


def score(rows,fit):
    _,y,cases=tasks(fit)
    groups={}
    checks={}
    for key,methods in rows.items():
        seed,case,budget=key.split('/')
        x,edge,_=cases[case]
        g=groups[key]={}
        base=np.array(rows[f'{seed}/{case}/0'][MAIN]['acts'])[:,0]
        for m,rec in methods.items():
            a,_,mask=np.array(rec['acts']).T
            assert np.isin(mask,[4,6]).all()
            used=mask==6
            kept=int((used&~edge).sum())
            lost=int((~used&~edge).sum())
            leaks=int((used&edge).sum())
            skip=int((a<0).sum())
            wrong=int(((a>=0)&(a!=y)).sum())
            cost=skip+4*wrong
            n=len(rec['asked'])
            g[m]=dict(n=n,kept=kept,lost=lost,leaks=leaks,right=int((a==y).sum()),
              wrong=wrong,skip=skip,cost=cost,loss4=4*cost+lost,
              repair=int(((base>=0)&(base!=y)&(a==y)).sum()),
              damage=int(((base==y)&(a!=y)&(a>=0)).sum()))
            checks[key+'/'+m]=leaks==0 and n==int((x[:,0]==x[:,1]).sum())*int(budget)//4 and (budget!='4' or lost==0)
    for seed in map(str,SEEDS):
        for case in CASES:
            key=seed+'/'+case
            g=groups[key+'/2']
            z=g[MAIN]
            checks[key+'/benefit']=z['loss4']<min(g['order']['loss4'],groups[key+'/0'][MAIN]['loss4'])
            checks[key+'/trade']=100*z['loss4']<=103*min(g['preserve']['loss4'],g['value']['loss4'])
            checks[key+'/kept']=100*z['kept']>=95*g['preserve']['kept']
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
