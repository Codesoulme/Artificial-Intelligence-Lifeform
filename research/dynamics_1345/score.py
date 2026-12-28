"""Compare dynamic filtering on matched stationary and changing streams."""
from pathlib import Path
import sys
import time
from train import (ROOT,read,save,digest,SEEDS,fingerprint,np,MAIN,CASES,ARMS,model as load_policy,
                   choose,reports,streams,rounded,update,track,predict,decide)


def evaluate(fit,root=ROOT/'results'):
    rows={}
    for seed in map(str,SEEDS):
        raw=read(root/(seed+'.json.gz'))
        policy,z,learning=load_policy(int(seed))
        assert raw['policy']==policy and raw['model']==z and raw['learning']==learning
        hazard=learning['hazard']
        for k,u in zip(fit['widths'],fit['seeds']):
            saved=raw['records'][str(k)]
            p,idx=choose(policy,k,u,fit['count'])
            assert saved['checksum']==fingerprint(saved['body']) and saved['body']['idx']==idx
            x,y,_=reports(u,fit['count'],k)
            data,r,flag=streams(u,fit['count'],k)
            vals=x[idx].copy()
            vals[flag[idx],2]=vals[flag[idx],1]
            eligible=rounded(p[:,0])>=7500000
            results={}
            for case,(a,b) in data.items():
                yes,same=a[:,idx],b[:,idx]
                prior=np.asarray(saved['body']['prefix'][case])
                final=track(z,k,yes[12:],same[12:],hazard,prior)
                assert np.array_equal(final,track(z,k,yes,same,hazard))
                rates=dict(dynamic=predict(z,final),known=predict(z,track(z,k,yes,same,.04)),
                          naive=np.zeros(len(idx)),rate=r[idx],flag=flag[idx].astype(float))
                for name,n in [('fixed',24),('four',4),('eight',8)]:
                    rates[name]=predict(z,update(z,k,yes[-n:],same[-n:]))
                results[case]={m:dict(results=decide(vals,p[idx],k,v).tolist(),forecast=rounded(v).tolist())
                               for m,v in rates.items()}
                for m in ('rate','flag','naive','four'):
                    assert results[case][m]==results['steady'][m]
            rows[f'{seed}/{k}']=dict(n=int(eligible.sum()),prior=int(((x[:,0]!=y)&eligible).sum()),
                  y=y[idx].tolist(),obs=vals.tolist(),flag=flag[idx].astype(int).tolist(),
                  methods=results,hazard=hazard)
    return rows


def score(rows,fit):
    groups={}
    checks={}
    for key,z in rows.items():
        old=np.array(z['obs'])[:,0]
        y=np.array(z['y'])
        good=old==y
        copy=np.array(z['flag'])
        g=groups[key]=dict(n=z['n'],asked=len(y),prior=z['prior'],found=int((~good).sum()),
                           copied=int(copy.sum()),tests={})
        tests=g['tests']
        checks[key+'/rate']=abs(z['hazard']-.04)<=.01
        for case,arms in z['methods'].items():
            t=tests[case]={}
            for name,rec in arms.items():
                a=np.array(rec['results'])[:,0]
                delta=np.array(rec['forecast'],dtype=np.int64)-10000000*copy
                right=a==y
                wrong=(a>=0)&~right
                repair=int((~good&right).sum())
                damage=int((good&wrong).sum())
                cost=4*(z['prior']-g['found']+int(wrong.sum()))+int((a<0).sum())
                t[name]=dict(repair=repair,damage=damage,net=repair-damage,cost=cost,
                          lost=int((good&(a<0)).sum()),withdraw=int((~good&(a<0)).sum()),
                          squared=int(delta@delta))
            tag=key+'/'+case
            a,b=t[MAIN],t['fixed']
            checks[tag+'/net']=a['net']>0
            checks[tag+'/harm']=4*a['damage']<=a['repair']
            checks[tag+'/cost']=a['cost']<4*z['prior']
            if case=='steady':
                checks[tag+'/retain']=5*a['net']>=4*b['net']
                checks[tag+'/fee']=100*a['cost']<=105*b['cost']
            else:
                checks[tag+'/repair']=a['net']>b['net']
                checks[tag+'/damage']=a['damage']<b['damage']
                checks[tag+'/mse']=a['squared']<b['squared']
        def total(m):
            return sum(t[m]['cost'] for t in tests.values())
        checks[key+'/window']=100*total(MAIN)<=103*min(total('four'),total('eight'))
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
