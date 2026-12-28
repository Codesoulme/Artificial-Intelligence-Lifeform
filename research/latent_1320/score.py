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
            ref=filter_all(a,b,dict(rates=[r[0]],enter=.08,stay=.5),[r[1]])
            acts={m:decide(np.asarray(data[case][m])).tolist() for m in NAMES}
            acts.update(exact=decide(ref).tolist(),last=a.tolist(),agree=np.where(a==b,a,-1).tolist())
            rows[seed+'/'+case]=dict(acts=acts,posterior=ref.tolist())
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
        late=np.indices(y.shape)[0]>=32
        masks=dict(all=late|~late,late=late,early=~late)
        g=groups[key]={}
        for m,act in row['acts'].items():
            g[m]={name:measure(y[q],np.asarray(act)[q],p[q]) for name,q in masks.items()}
    for seed in map(str,SEEDS):
        def risk(case,m):
            return groups[seed+'/'+case][m]['late']['risk']
        for case in CASES:
            n=groups[seed+'/'+case][MAIN]['late']['total']
            checks[seed+'/'+case+'/gap']=risk(case,MAIN)-risk(case,'exact')<=.025*n
        sums={m:sum(risk(case,m) for case in CASES) for m in NAMES}
        checks[seed+'/mixed']=sums[MAIN]<sums['mixed']
        checks[seed+'/partial']=risk('partial',MAIN)<risk('partial','ends')
        checks[seed+'/estimate']=abs(sums[MAIN]-sums['known'])<=.005*n*len(CASES)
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
