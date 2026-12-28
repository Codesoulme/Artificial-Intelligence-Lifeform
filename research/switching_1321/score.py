"""Compare decisions by conditional and realized costs on the same prefixes."""
from pathlib import Path
import time
import sys
from train import read,save,digest,ROOT,SEEDS,MAIN,NAMES,CASES,filter_all,np


def decide(p):
    return np.where(p<=.25,0,np.where(p>=.75,1,-1))


def evaluate(fit,root=ROOT/'results'):
    rows={}
    for seed in map(str,SEEDS):
        data=read(root/(seed+'.json.gz'))['records']
        for case,r in CASES.items():
            a,b=(np.array(fit[case][k]) for k in ('a','b'))
            ref,_=filter_all(a,b,dict(rates=[.08],enter=.08,stay=.5),0.,r)
            acts={m:decide(np.asarray(data[case][m]['p'])).tolist() for m in NAMES}
            acts['exact']=decide(ref).tolist()
            confirm={}
            for m in NAMES:
                mass=np.array(data[case][m]['mass'])[64:,:,r[1]]
                runs=np.lib.stride_tricks.sliding_window_view(mass>=.5,4,axis=0).all(axis=2)
                confirm[m]=np.where(runs.any(0),runs.argmax(0)+4,-1).tolist()
            rows[seed+'/'+case]=dict(acts=acts,posterior=ref.tolist(),confirm=confirm)
    return rows


def measure(y,v,p):
    wrong=int(((y!=v)&(v>=0)).sum())
    defer=int((v<0).sum())
    risk=np.where(v<0,1,np.where(v==0,4*p,4*(1-p)))
    return dict(total=y.size,correct=y.size-wrong-defer,wrong=wrong,defer=defer,
                cost=4*wrong+defer,risk=round(float(risk.sum()),6))


def score(rows,fit):
    groups={}
    checks={}
    for key,row in rows.items():
        case=key.split('/')[1]
        y=np.array(fit[case]['truth'])
        p=np.array(row['posterior'])
        t=np.indices(y.shape)[0]
        masks=dict(all=t>=0,late=t>=64,start=(t>=64)&(t<72),middle=(t>=72)&(t<96),tail=t>=96)
        g=groups[key]={}
        for m,act in row['acts'].items():
            v=np.array(act)
            g[m]={name:measure(y[q],v[q],p[q]) for name,q in masks.items()}
            run=np.zeros(y.shape[1],int)
            worst=0
            for bad in ((y!=v)&(v>=0))[64:]:
                run=(run+1)*bad
                worst=max(worst,int(run.max()))
            g[m]['worst']=worst
            if m!='exact':
                ok=[i for i in row['confirm'][m] if i>0]
                g[m]['confirmed']=len(ok)
                g[m]['median']=float(np.median(ok)) if ok else None
    for seed in map(str,SEEDS):
        def result(case,m):
            return groups[seed+'/'+case][m]
        def total(m):
            return sum(result(c,m)['late']['risk'] for c in ('up','down'))
        for m in ('static','fresh'):
            checks[seed+'/'+m]=total(MAIN)<total(m)
        for c in ('up','down'):
            checks[seed+'/'+c+'/tail']=result(c,MAIN)['tail']['risk']-result(c,'exact')['tail']['risk']<=.025*6144
            checks[seed+'/'+c+'/confirm']=result(c,MAIN)['confirmed']>=.8*96
        for c in ('independent','copy'):
            checks[seed+'/'+c]=result(c,MAIN)['late']['risk']-result(c,'static')['late']['risk']<=.01*9216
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
