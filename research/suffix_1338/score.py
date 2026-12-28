"""Counterfactual prefix pairs scored in tenths of expected decision cost."""
from pathlib import Path
import sys
import time
from train import (read,save,digest,ROOT,SEEDS,MAIN,CASES,LENGTHS,tasks,fit_model,
                   forecast,predict,capture,fingerprint,np)


def reference(x,rate):
    prob=np.full(2,.5)
    for row in x:
        a=np.where(row>0,.8,.2)
        post=prob*a/(prob*a+(1-prob)*(1-a))
        prob=rate+(1-2*rate)*post
    return capture(.2+.75*prob)


def evaluate(fit,root=ROOT/'results'):
    rows={}
    for seed in map(str,SEEDS):
        raw=read(root/(seed+'.json.gz'))
        models,trace=fit_model(int(seed))
        assert trace==raw['trace']
        for key,prefix,tails in tasks(fit):
            paths=raw['records'][key]
            initial={}
            for m,params in models.items():
                saved=paths[m]['body']
                assert fingerprint(saved)==paths[m]['checksum']
                assert saved['prefix']==prefix.tolist()
                initial[m]=np.array(saved['state'])
                assert np.array_equal(predict(params,prefix)[1],initial[m])
            for length,tail in tails.items():
                suffix=np.repeat(tail[:,None],2,axis=1)
                x=np.vstack([prefix,suffix])
                methods={}
                for m,params in models.items():
                    v=capture(predict(params,suffix,initial[m])[0])
                    assert v==paths[m]['results'][str(length)]
                    methods[m]=v
                methods['reset']=capture(predict(models[MAIN],suffix)[0])
                methods['two']=reference(x[-2:],0.)
                methods['four']=reference(x[-4:],0.)
                methods['counts']=reference(x,0.)
                methods['filter']=reference(x,.02)
                rows[f'{seed}/{key}/{length}']=methods
    return rows


def score(rows,fit):
    groups={}
    checks={}
    long_checks={}
    for key,row in rows.items():
        seed,case,task,length=key.split('/')
        g=groups.setdefault(f'{seed}/{case}/{length}',{})
        for m,ans in row.items():
            z=g.setdefault(m,dict(n=0,right=0,reverse=0,both=0,neither=0,delta=0,cost10=0))
            a,b=ans['acts']
            z['n']+=1
            z[{(1,0):'right',(0,1):'reverse',(1,1):'both',(0,0):'neither'}[a,b]]+=1
            z['delta']+=ans['scores'][0]-ans['scores'][1]
            z['cost10']+=20-8*a+22*b
    for seed in map(str,SEEDS):
        for case in CASES:
            for length in (0,4,8,16,32):
                k=f'{seed}/{case}/{length}'
                g=groups[k]
                z=g[MAIN]
                if length==0:
                    checks[k+'/initial']=10*z['right']>=9*z['n']
                    continue
                selected=long_checks if length>=16 else checks
                selected[k+'/pair']=10*z['right']>=7*z['n']
                selected[k+'/reverse']=20*z['reverse']<=z['n']
                if length<16:
                    checks[k+'/cost']=z['cost10']<min([20*z['n']]+[g[m]['cost10'] for m in ('reset','two','four')])
    return dict(groups=groups,checks=checks,long_checks=long_checks,
                keep=all(checks.values()),extended=all(long_checks.values()))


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
